"""Grouped exclusion-score caches and shared campaign metric utilities.

For each setup, an outer/validation pair excludes two grouped folds from fitting.
The remaining three folds train the estimator. The saved matrix records predictions
for each excluded fold in the opposite outer/validation orientation. The fixed-setup
five-fold homology-clustered cross-validation is implemented in pythia.grouped_evaluation.

One fit per distinct three-fold training set and seed supplies scores for both
excluded folds. Multinomial naive Bayes uses training-fitted min–max scaling
with clipping to keep held-out features nonnegative.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import warnings

# Pin all numerical libraries before importing NumPy or estimator libraries.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed, parallel_config
from numpy.lib.format import open_memmap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pythia.seqsearch import (  # noqa: E402
    POLYMERS,
    build_features,
    polymer_table,
    feature_set_combinations,
)
from pythia.classifiers import build_classifiers  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
PUBLISHED_CHECKPOINTS = ROOT / "results" / "nested" / "checkpoints"
CHECKPOINTS = ROOT / "figure-build" / "classifier_search"

from pythia.seeds import MODEL_SEEDS as SEEDS
ALGORITHM_VERSION = 3
DEFAULT_BOOTSTRAPS = 100_000


def _atomic_json(path: Path, value: dict) -> None:
    """Write JSON without leaving a partially written state file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _array_fingerprint(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def grouped_inputs(polymer: str):
    """Derive the setup inventory, labels and fold identities from the study design."""
    table = polymer_table(polymer)
    models = build_classifiers(SEEDS[0])
    cells = np.array(sorted(f"{features}|{model}" for features in feature_set_combinations()
                            for model in models))
    if len(cells) != 360:
        raise ValueError("The search requires all 24 classifiers and 15 feature sets. Install environment.yml.")
    return (cells, table.label.to_numpy(dtype=int), table.sequence_fold.to_numpy(dtype=int),
            table.protein_id.to_numpy(dtype=str))


def _score_fold_pair(model, x_train, y_train, x_a, x_b):
    """Fit each estimator seed once and score both excluded folds separately."""
    _, stochastic, _, _ = build_classifiers(SEEDS[0])[model]
    predictions_a, predictions_b = [], []
    for seed in SEEDS if stochastic else SEEDS[:1]:
        estimator = build_classifiers(seed)[model][0]
        estimator.fit(x_train, y_train)
        for features, values in ((x_a, predictions_a), (x_b, predictions_b)):
            score = np.asarray(estimator.predict_proba(features)[:, 1], dtype=float)
            if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
                raise ValueError(f"{model} emitted invalid probabilities.")
            values.append(score)
    return np.mean(predictions_a, axis=0), np.mean(predictions_b, axis=0)


def _fit_setup(polymer, cell_index, cell, x, y, folds):
    model = cell.rsplit("|", 1)[1]
    scores = np.full((5, len(y)), np.nan, dtype=np.float32)
    started = time.monotonic()
    for a in range(5):
        for b in range(a + 1, 5):
            a_rows, b_rows = folds == a, folds == b
            train = ~(a_rows | b_rows)
            score_a, score_b = _score_fold_pair(model, x[train], y[train], x[a_rows], x[b_rows])
            scores[a, b_rows] = score_b
            scores[b, a_rows] = score_a
    return polymer, cell_index, scores, time.monotonic() - started


def _open_checkpoint(
    polymer: str,
    cells: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    protein_ids: np.ndarray,
    checkpoints: Path,
):
    directory = checkpoints / polymer
    score_path = directory / "pairwise_scores.npy"
    state_path = directory / "state.json"
    directory.mkdir(parents=True, exist_ok=True)
    unique_folds = np.array(sorted(np.unique(folds)), dtype=int)
    if not np.array_equal(unique_folds, np.arange(5)):
        raise ValueError(f"{polymer}: expected folds 0..4, found {unique_folds.tolist()}.")

    fingerprint = _array_fingerprint(cells, y, folds, protein_ids)
    expected = {
        "algorithm_version": ALGORITHM_VERSION,
        "polymer": polymer,
        "fingerprint": fingerprint,
        "shape": [int(len(cells)), 5, int(len(y))],
        "seeds": SEEDS,
    }

    if state_path.exists() != score_path.exists():
        raise RuntimeError(
            f"{polymer}: incomplete checkpoint pair. Remove {directory} and restart."
        )
    if state_path.exists():
        state = json.loads(state_path.read_text())
        for key, value in expected.items():
            if state.get(key) != value:
                raise RuntimeError(
                    f"{polymer}: checkpoint metadata mismatch for {key}: "
                    f"{state.get(key)!r} != {value!r}."
                )
        completed = set(int(i) for i in state.get("completed_cells", []))
        scores = np.load(score_path, mmap_mode="r+")
    else:
        scores = open_memmap(
            score_path,
            mode="w+",
            dtype=np.float32,
            shape=tuple(expected["shape"]),
        )
        scores[:] = np.nan
        scores.flush()
        completed = set()
        state = {
            **expected,
            "completed_cells": [],
            "created_utc": pd.Timestamp.utcnow().isoformat(),
        }
        _atomic_json(state_path, state)
    return scores, state, state_path, completed


def _validate_completed_cell(
    scores: np.ndarray,
    cell_index: int,
    folds: np.ndarray,
) -> None:
    """Every outer row must cover its four training folds and only those folds."""
    for outer in range(5):
        needed = folds != outer
        if not np.isfinite(scores[cell_index, outer, needed]).all():
            raise RuntimeError(
                f"Checkpoint cell {cell_index}, outer fold {outer} is incomplete."
            )
        if np.isfinite(scores[cell_index, outer, ~needed]).any():
            raise RuntimeError(
                f"Checkpoint cell {cell_index}, outer fold {outer} contains a "
                "prediction for the test fold."
            )


def refit_classifier_search(polymers=POLYMERS, *, checkpoints: Path = CHECKPOINTS,
                            workers: int | None = None, restart_completed: bool = False):
    """Train the 360 setups per polymer and save results from this run for resumption."""
    workers = cpu_count() if workers is None else workers
    runs = {}
    for polymer in polymers:
        cells, y, folds, protein_ids = grouped_inputs(polymer)
        scores, state, state_path, completed = _open_checkpoint(
            polymer, cells, y, folds, protein_ids, checkpoints,
        )
        runs[polymer] = scores, state, state_path, completed, cells, folds, y, protein_ids

    if restart_completed and all(len(run[3]) == len(run[4]) for run in runs.values()):
        for _, state, state_path, completed, *_ in runs.values():
            completed.clear()
            state["completed_cells"] = []
            _atomic_json(state_path, state)

    tasks = []
    for polymer, (scores, _, _, completed, cells, folds, y, protein_ids) in runs.items():
        for index in completed:
            _validate_completed_cell(scores, index, folds)
        if len(completed) == len(cells):
            continue
        features = {key: np.asarray(values, dtype=float)
                    for key, values in build_features(protein_ids).items()}
        for index, cell in enumerate(cells):
            if index not in completed:
                feature_set = str(cell).rsplit("|", 1)[0]
                tasks.append((polymer, index, str(cell), features[feature_set], y, folds))

    if tasks:
        total = sum(len(run[4]) for run in runs.values())
        workers = min(workers, len(tasks))
        print(f"Fitting {len(tasks):,} remaining classifier setups using {workers} workers.", flush=True)
        # Spread the expensive tree and ensemble fits across workers without changing any fit seed.
        order = np.random.default_rng(0).permutation(len(tasks))
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1)(
                delayed(_fit_setup)(*tasks[index]) for index in order
            )
            with tqdm(total=total, initial=total-len(tasks), desc="Training classifier setups",
                      unit="setup", mininterval=2) as progress:
                for polymer, index, values, seconds in results:
                    scores, state, state_path, completed, cells, folds, *_ = runs[polymer]
                    scores[index] = values
                    scores.flush()
                    _validate_completed_cell(scores, index, folds)
                    completed.add(index)
                    state["completed_cells"] = sorted(completed)
                    state["updated_utc"] = pd.Timestamp.utcnow().isoformat()
                    state["last_cell"] = str(cells[index])
                    state["last_cell_seconds"] = round(seconds, 3)
                    _atomic_json(state_path, state)
                    progress.update()
    return {polymer: Path(run[0].filename) for polymer, run in runs.items()}


def compare_classifier_scores(checkpoints: Path, polymers=POLYMERS) -> tuple[int, int]:
    """Count exact matches against the published finite float32 predictions."""
    matches = total = 0
    for polymer in polymers:
        current = checkpoints / polymer
        published = PUBLISHED_CHECKPOINTS / polymer
        current_state = json.loads((current / "state.json").read_text())
        published_state = json.loads((published / "state.json").read_text())
        for key in ("fingerprint", "shape", "seeds", "completed_cells"):
            if current_state[key] != published_state[key]:
                raise ValueError(f"{polymer}: regenerated and published score files differ in {key}")
        regenerated = np.load(current / "pairwise_scores.npy", mmap_mode="r")
        expected = np.load(published / "pairwise_scores.npy", mmap_mode="r")
        finite = np.isfinite(expected)
        total += int(finite.sum())
        matches += int(np.count_nonzero((regenerated == expected) & finite))
    return matches, total


def compute_pairwise_predictions(polymer: str) -> Path:
    """Train one polymer's setup inventory through the CLI."""
    return refit_classifier_search((polymer,))[polymer]


def _best_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    """Choose a threshold on permitted validation probabilities only."""
    grid = np.unique(np.quantile(probability, np.linspace(0.02, 0.98, 193)))
    best_mcc, best_threshold = -2.0, 0.5
    for threshold in grid:
        calls = (probability >= threshold).astype(int)
        if 0 < calls.sum() < len(calls):
            mcc = matthews_corrcoef(y, calls)
            if mcc > best_mcc:
                best_mcc = float(mcc)
                best_threshold = float(threshold)
    return best_threshold, best_mcc


def _confusion_metrics(y: np.ndarray, call: np.ndarray) -> dict:
    tp = int(np.sum((y == 1) & (call == 1)))
    fp = int(np.sum((y == 0) & (call == 1)))
    tn = int(np.sum((y == 0) & (call == 0)))
    fn = int(np.sum((y == 1) & (call == 0)))
    return {
        "mcc": float(matthews_corrcoef(y, call)),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "precision": tp / max(tp + fp, 1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _cluster_bootstrap(
    y: np.ndarray,
    score: np.ndarray,
    univariate_score: np.ndarray,
    call: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int,
    seed: int,
    description: str,
    show_progress: bool = True,
) -> dict:
    """Cluster-resampled intervals and a centered one-sided bootstrap AUC test.

    The p-value is P*(AUC* - AUC >= AUC - 0.5), estimated from the cluster
    bootstrap. It is a conditional bootstrap test of the outer predictions,
    not an exact or assumption-free permutation test.
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_rows = [np.flatnonzero(groups == group) for group in unique_groups]
    observed_auc = float(roc_auc_score(y, score))
    observed_univariate_auc = float(roc_auc_score(y, univariate_score))
    auc_values = np.empty(n_bootstrap, dtype=np.float32)
    univariate_auc_values = np.empty(n_bootstrap, dtype=np.float32)
    model_minus_univariate_values = np.empty(n_bootstrap, dtype=np.float32)
    ap_values = np.empty(n_bootstrap, dtype=np.float32)
    mcc_values = np.empty(n_bootstrap, dtype=np.float32)
    valid = 0
    progress = tqdm(
        total=n_bootstrap,
        desc=description,
        unit="bootstrap",
        disable=not show_progress,
    )
    while valid < n_bootstrap:
        picked = rng.integers(0, len(unique_groups), size=len(unique_groups))
        rows = np.concatenate([group_rows[index] for index in picked])
        if np.unique(y[rows]).size < 2:
            continue
        auc_values[valid] = roc_auc_score(y[rows], score[rows])
        univariate_auc_values[valid] = roc_auc_score(
            y[rows], univariate_score[rows]
        )
        model_minus_univariate_values[valid] = (
            auc_values[valid] - univariate_auc_values[valid]
        )
        ap_values[valid] = average_precision_score(y[rows], score[rows])
        mcc_values[valid] = matthews_corrcoef(y[rows], call[rows])
        valid += 1
        progress.update()
    progress.close()
    delta = observed_auc - 0.5
    p_value = (1 + int(np.sum((auc_values - observed_auc) >= delta))) / (
        n_bootstrap + 1
    )
    univariate_delta = observed_univariate_auc - 0.5
    univariate_p_value = (
        1
        + int(
            np.sum(
                (univariate_auc_values - observed_univariate_auc)
                >= univariate_delta
            )
        )
    ) / (n_bootstrap + 1)
    return {
        "auc_lo": float(np.percentile(auc_values, 2.5)),
        "auc_hi": float(np.percentile(auc_values, 97.5)),
        "ap_lo": float(np.percentile(ap_values, 2.5)),
        "ap_hi": float(np.percentile(ap_values, 97.5)),
        "mcc_lo": float(np.percentile(mcc_values, 2.5)),
        "mcc_hi": float(np.percentile(mcc_values, 97.5)),
        "p_bootstrap_centered": float(p_value),
        "univariate_auc_lo": float(np.percentile(univariate_auc_values, 2.5)),
        "univariate_auc_hi": float(np.percentile(univariate_auc_values, 97.5)),
        "univariate_p_bootstrap_centered": float(univariate_p_value),
        "model_minus_univariate_auc_lo": float(
            np.percentile(model_minus_univariate_values, 2.5)
        ),
        "model_minus_univariate_auc_hi": float(
            np.percentile(model_minus_univariate_values, 97.5)
        ),
        "n_bootstrap": int(n_bootstrap),
    }


def _holm(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def main(argv=None):
    """Run homology-clustered cross-validation from the command line."""
    from pythia.grouped_evaluation import main as evaluate
    evaluate(argv)


if __name__ == "__main__":
    main()
