"""Five-fold homology-clustered cross-validation with inner calibration and threshold determination.

Every one of the 360 fixed classifier/feature setups is evaluated on every outer
fold. There is no architecture or feature selection inside a fold. The
classifier search produces both validation and test scores from three-fold fits. Each of the four fits is evaluated separately on its common outer fold.
There is no additional four-fold fit or best-setup choice.

Each setup has 20 outer evaluations (five outer folds by four inner fits). The
reported mean is the mean of those metrics, not a metric of averaged predictions.
The six random forests selected for release were evaluated separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from scipy.stats import norm
from tqdm.auto import tqdm

from pythia.nested import (
    CHECKPOINTS,
    ALGORITHM_VERSION as CACHE_VERSION, SEEDS, _array_fingerprint,
    _confusion_metrics, _holm, compute_pairwise_predictions,
    grouped_inputs,
)
from pythia.classifiers import build_classifiers
from pythia.seqsearch import FEATURE_SET_KEYS, FEATURE_SET_SIZES, POLYMERS, polymer_table

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figure-build" / "grouped_evaluation"
PROTOCOL = "five-fold homology-clustered cross-validation with inner calibration and threshold determination"
ALGORITHM_VERSION = 1
DEFAULT_BOOTSTRAPS = 4_000


def best_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, float, bool]:
    """Same quantile grid and first-max tie rule as the campaign; vectorized counts.

    A constant probability cannot produce a nondegenerate call on this grid.
    In that case retain the documented 0.5 fallback and report its actual MCC.
    This does not modify the campaign's existing threshold implementation.
    """
    grid = np.unique(np.quantile(probability, np.linspace(0.02, 0.98, 193)))
    order = np.argsort(probability, kind="stable")
    p = probability[order]
    positive_prefix = np.r_[0, np.cumsum(y[order])]
    left = np.searchsorted(p, grid, side="left")
    fn = positive_prefix[left].astype(float)
    tn = left - fn
    tp = float(y.sum()) - fn
    fp = len(y) - left - tp
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denominator,
                    out=np.full(len(grid), -np.inf), where=denominator > 0)
    if not np.isfinite(mcc).any():
        return 0.5, float(matthews_corrcoef(y, probability >= 0.5)), True
    k = int(np.argmax(mcc))
    return float(grid[k]), float(mcc[k]), False


def calibrate_fold(inner_raw: np.ndarray, y_development: np.ndarray,
                   outer_raw: np.ndarray) -> tuple[np.ndarray, float, dict]:
    """The interface deliberately accepts no outer labels or competing setups."""
    platt = LogisticRegression(C=1e6, solver="lbfgs", random_state=0)
    platt.fit(inner_raw.reshape(-1, 1), y_development)
    inner_probability = platt.predict_proba(inner_raw.reshape(-1, 1))[:, 1]
    threshold, mcc, fallback = best_threshold(y_development, inner_probability)
    probability = platt.predict_proba(outer_raw.reshape(-1, 1))[:, 1]
    return probability, threshold, {
        "platt_slope": float(platt.coef_[0, 0]),
        "platt_intercept": float(platt.intercept_[0]),
        "inner_threshold_mcc": mcc,
        "constant_probability_fallback": fallback,
    }


def _source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize_polymer(polymer: str, *, out: Path = OUT, checkpoints: Path = CHECKPOINTS,
                     progress: bool = True) -> pd.DataFrame:
    cells, y, folds, ids = grouped_inputs(polymer)
    table = polymer_table(polymer)
    if not (np.array_equal(ids, table.protein_id.astype(str))
            and np.array_equal(y, table.label.astype(int))
            and np.array_equal(folds, table.sequence_fold.astype(int))):
        raise ValueError(f"{polymer}: cache labels, IDs or folds differ from the dataset")
    if table.groupby("group_id").sequence_fold.nunique().max() != 1:
        raise ValueError(f"{polymer}: a sequence cluster crosses folds")
    checkpoint = checkpoints / polymer
    inner = np.load(checkpoint / "pairwise_scores.npy", mmap_mode="r")
    state = json.loads((checkpoint / "state.json").read_text())
    if (state["fingerprint"] != _array_fingerprint(cells, y, folds, ids)
            or state["algorithm_version"] != CACHE_VERSION or state["seeds"] != SEEDS
            or sorted(state["completed_cells"]) != list(range(360))
            or inner.shape != (360, 5, len(y))):
        raise ValueError(f"{polymer}: incomplete or incompatible prediction cache")
    # Offset 1..4 identifies the validation fold relative to each outer fold.
    # For outer f / validation g, inner[:, g, rows_f] holds test scores from
    # exactly the training subset excluding f and g. Its opposite orientation
    # inner[:, f, rows_g] holds the corresponding validation scores.
    raw = np.full((360, 4, len(y)), np.nan)
    probability = np.full_like(raw, np.nan)
    thresholds = np.full((360, 4, 5), np.nan)
    records, fold_metrics = [], []
    for outer in range(5):
        development, test = folds != outer, folds == outer
        if (not np.isfinite(inner[:, outer, development]).all()
                or not np.isnan(inner[:, outer, test]).all()):
            raise ValueError(f"{polymer}: outer fold {outer} violates inner isolation")
        for offset in range(1, 5):
            validation = (outer + offset) % 5
            validation_rows = folds == validation
            for k, cell in enumerate(tqdm(cells, desc=f"{polymer} test {outer} val {validation}",
                                           leave=False, disable=not progress)):
                calibration_rows = validation_rows
                inner_raw = np.asarray(inner[k, outer, calibration_rows], dtype=float)
                outer_raw = np.asarray(inner[k, validation, test], dtype=float)
                p, threshold, audit = calibrate_fold(inner_raw, y[calibration_rows], outer_raw)
                raw[k, offset-1, test] = outer_raw
                probability[k, offset-1, test] = p
                thresholds[k, offset-1, outer] = threshold
                features, model = str(cell).rsplit("|", 1)
                metadata = {"polymer": polymer, "cell": str(cell), "features": features,
                            "model": model, "outer_fold": outer, "validation_fold": validation,
                            "validation_offset": offset,
                            "train_folds": ",".join(str(f) for f in range(5) if f not in [outer, validation]),
                            "n_train": int(((folds != outer) & (folds != validation)).sum()),
                            "n_calibration": int(calibration_rows.sum()), "n_test": int(test.sum())}
                records.append({**metadata, "threshold": threshold, **audit})
                call = p >= threshold
                fold_metrics.append({**metadata, "auc": roc_auc_score(y[test], outer_raw),
                                     "ap": average_precision_score(y[test], outer_raw),
                                     "brier": float(np.mean((p-y[test])**2)),
                                     **_confusion_metrics(y[test], call)})
    if not np.isfinite(raw).all() or not np.isfinite(probability).all():
        raise ValueError(f"{polymer}: invalid or incomplete outer predictions")
    calls = (probability >= thresholds[:, :, folds]).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    (out / "preds").mkdir(exist_ok=True)
    groups = table.group_id.to_numpy(dtype=str)
    np.savez_compressed(out / "preds" / f"{polymer}.npz", cells=cells, raw_score=raw,
                        probability=probability, call=calls, threshold=thresholds,
                        y=y, fold=folds, protein_id=ids, group_id=groups)
    audit = pd.DataFrame(records)
    audit.to_csv(out / f"fold_calibration_{polymer}.csv", index=False)
    fold_metrics = pd.DataFrame(fold_metrics)
    fold_metrics.to_csv(out / f"outer_metrics_{polymer}.csv", index=False)
    means = fold_metrics.groupby("cell")[["auc", "ap", "mcc", "brier", "sensitivity", "specificity", "precision"]].mean()
    classifiers = build_classifiers(SEEDS[0])
    rows = []
    for cell in cells:
        features, model = str(cell).rsplit("|", 1)
        n_features = sum(FEATURE_SET_SIZES[key] for key in FEATURE_SET_KEYS if key in features.split("+"))
        slopes = audit.loc[audit.cell == cell, "platt_slope"]
        points = fold_metrics.loc[fold_metrics.cell == cell, "auc"]
        rows.append({"polymer": polymer, "cell": str(cell), "features": features, "model": model,
                     "family": classifiers[model][2], "n": len(y), "prevalence": float(y.mean()),
                     "n_features": n_features,
                     "n_outer_evaluations": 20, **means.loc[cell].to_dict(),
                     "individual_auc_min": float(points.min()), "individual_auc_max": float(points.max()),
                     "negative_platt_folds": int((slopes < 0).sum()),
                     "calibration": "individual validation fold", "evaluation": PROTOCOL})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / f"metrics_{polymer}.csv", index=False)
    provenance = {"protocol": PROTOCOL, "algorithm_version": ALGORITHM_VERSION,
                  "inner_cache_version": CACHE_VERSION, "model_seeds": SEEDS,
                  "cells": 360, "outer_folds": 5, "fits_per_outer_fold": 4,
                  "recipe_selection": False, "calibration": "individual validation fold",
                  "bar_statistic": "arithmetic mean of 20 individual outer-fold AUCs; not AUC of averaged predictions",
                  "sources": {str(p.relative_to(ROOT)): _source_hash(p) for p in [
                      checkpoint / "pairwise_scores.npy", checkpoint / "state.json",
                      ROOT / "figure-build/data/outer_folds.csv"]}}
    (out / f"provenance_{polymer}.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return metrics




def cell_intervals(polymer: str, n_bootstrap: int = DEFAULT_BOOTSTRAPS,
                   cell_indices: list[int] | None = None, *, out: Path = OUT,
                   progress: bool = True) -> pd.DataFrame:
    """Resample whole clusters, recomputing the mean of all 20 test evaluations.

    The same cluster multiplicities apply to all setups and all rotations. Folds
    and models are not independent sampling units. Draws must retain both label
    classes in every outer fold so every constituent AUC is defined. The bootstrap uses seed 7 and fixed predictions from the fitted models.
    """
    z = np.load(out / "preds" / f"{polymer}.npz", allow_pickle=False)
    y, folds, cells = z["y"], z["fold"], z["cells"].astype(str)
    raw_score, calls = z["raw_score"], z["call"]
    groups, gi = np.unique(z["group_id"].astype(str), return_inverse=True)
    rng = np.random.default_rng(7)
    weights = []
    valid, attempted = 0, 0
    fold_counts = np.zeros((len(groups), 10))
    np.add.at(fold_counts, (gi, 2*folds+y), 1)
    while valid < n_bootstrap:
        batch = min(256, n_bootstrap-valid)
        picks = rng.integers(0, len(groups), size=(batch, len(groups)))
        counts = np.zeros((batch, len(groups)))
        np.add.at(counts, (np.repeat(np.arange(batch), len(groups)), picks.ravel()), 1)
        good = ((counts @ fold_counts) > 0).all(axis=1)
        weights.append(counts[good]); valid += int(good.sum()); attempted += batch
    weight = np.vstack(weights)
    # Each fold only uses counts for the clusters it contains. The same draws
    # still apply to every fit, and the weighted counts are identical.
    fold_inputs = []
    for outer in range(5):
        test = folds == outer
        test_groups, inverse = np.unique(gi[test], return_inverse=True)
        fold_inputs.append((test, y[test], inverse, weight[:, test_groups].copy(order="C"), len(test_groups)))
    records = []
    selected = range(len(cells)) if cell_indices is None else cell_indices
    for k in tqdm(selected, desc=f"{polymer} cluster intervals", disable=not progress):
        cell = cells[k]
        av, apv, mv = [np.zeros(n_bootstrap) for _ in range(3)]
        for test, yt, gt, fold_weight, n_groups in fold_inputs:
            for offset in range(4):
                score = raw_score[k, offset, test]
                _, si = np.unique(score, return_inverse=True)
                pos = np.zeros((n_groups, int(si.max())+1)); neg = np.zeros_like(pos)
                np.add.at(pos, (gt[yt == 1], si[yt == 1]), 1)
                np.add.at(neg, (gt[yt == 0], si[yt == 0]), 1)
                p, q = fold_weight @ pos, fold_weight @ neg
                np_, nq = p.sum(1), q.sum(1)
                av += (p*(np.cumsum(q, axis=1)-0.5*q)).sum(1)/(np_*nq)/20
                rp, rq = p[:, ::-1], q[:, ::-1]
                cp, cq = np.cumsum(rp, axis=1), np.cumsum(rq, axis=1)
                precision = np.divide(cp, cp+cq, out=np.zeros_like(cp), where=cp+cq>0)
                apv += (rp*precision).sum(1)/np_/20
                conf = np.zeros((n_groups, 4))
                np.add.at(conf, (gt, 2*yt+calls[k, offset, test]), 1)
                tn, fp, fn, tp = (fold_weight @ conf).T
                den = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
                mv += np.divide(tp*tn-fp*fn, den, out=np.zeros_like(den), where=den>0)/20
        r = {"cell": str(cell), "n_bootstrap": n_bootstrap, "bootstrap_seed": 7,
             "bootstrap_draws_attempted": attempted}
        for name, values in [("auc", av), ("ap", apv), ("mcc", mv)]:
            lo, hi = np.percentile(values.astype(np.float32), [2.5, 97.5])
            r.update({name+"_lo": float(lo), name+"_hi": float(hi)})
        records.append(r)
    metrics = pd.read_csv(out / f"metrics_{polymer}.csv")
    # Update the interval columns for the setups included in this calculation.
    updates = pd.DataFrame(records).set_index("cell")
    metrics = metrics.set_index("cell")
    for column in updates.columns:
        metrics.loc[updates.index, column] = updates[column]
    metrics = metrics.reset_index()
    metrics["screening_p_normal_approx"] = norm.sf((metrics.auc-0.5)/((metrics.auc_hi-metrics.auc_lo)/3.92))
    metrics.to_csv(out / f"metrics_{polymer}.csv", index=False)
    return metrics


def evaluate_polymer(polymer: str, *, out: Path, checkpoints: Path = CHECKPOINTS) -> None:
    """Evaluate one polymer using the scores generated by the classifier search."""
    finalize_polymer(polymer, out=out, checkpoints=checkpoints, progress=False)
    cell_intervals(polymer, out=out, progress=False)


def summarize_all(*, out: Path = OUT, echo: bool = True) -> pd.DataFrame:
    """Report every setup and summarize their distribution without selecting one.

    The exploratory screen uses Holm adjustment across all 2,160 setups.
    """
    all_metrics = pd.concat([pd.read_csv(out / f"metrics_{p}.csv") for p in POLYMERS], ignore_index=True)
    if len(all_metrics) != 2160 or all_metrics.duplicated(["polymer", "cell"]).any():
        raise ValueError("Expected all 2,160 fixed-setup polymer cells")
    all_metrics["interpretation"] = "mean of 20 outer-fold evaluations per setup; development-informed comparison"
    if "screening_p_normal_approx" in all_metrics:
        all_metrics["screening_p_holm_2160"] = _holm(all_metrics.screening_p_normal_approx.to_numpy())
        all_metrics["screening_holm_0_05"] = all_metrics.screening_p_holm_2160 < 0.05
        all_metrics["auc_ci_excludes_0_5"] = all_metrics.auc_lo > 0.5
    all_metrics.to_csv(out / "all_models.csv", index=False)
    rows = []
    for polymer in POLYMERS:
        m = all_metrics[all_metrics.polymer == polymer]
        r = {"polymer": polymer, "n_recipes": len(m), "n": int(m.n.iloc[0]),
             "prevalence": float(m.prevalence.iloc[0]),
             "negative_platt_folds": int(m.negative_platt_folds.sum())}
        if "screening_holm_0_05" in m:
            r["exploratory_holm_passes"] = int(m.screening_holm_0_05.sum())
        for name in ["auc", "ap", "mcc", "brier"]:
            r.update({name+"_median": float(m[name].median()),
                      name+"_min": float(m[name].min()), name+"_max": float(m[name].max())})
        rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    if echo:
        print(summary.to_string(index=False))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("polymers", nargs="*", choices=POLYMERS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--compute-inner", action="store_true",
                        help="Explicitly allow fitting any missing inner-cache cells; otherwise reuse only")
    args = parser.parse_args(argv)
    if not args.polymers and not args.summarize:
        parser.error("Specify polymers or --summarize")
    for polymer in args.polymers:
        if args.compute_inner:
            compute_pairwise_predictions(polymer)
        finalize_polymer(polymer)
        cell_intervals(polymer, args.bootstraps)
    if args.summarize:
        summarize_all()


if __name__ == "__main__":
    main()
