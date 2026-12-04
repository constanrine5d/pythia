"""Released models under a conventional train / validation / test regime.

Homology-clustered cross-validation evaluates every setup. This module fits
separate artifacts for the fixed setup under a train/validate/test split: one seed fixes the grouped
five-fold fold assignment and every source of estimator randomness, and each polymer gets
exactly one model per seed.

    folds        five cluster-grouped folds, built by pythia.data from the split seed
    rotation     r = split_seed % 5, so different seeds put different folds on test
    train        the three folds outside {test, validation}      3/5 of the dataset
    validation   fold (r + 1) % 5   -- Platt calibrator and the frozen MCC threshold
    test         fold r             -- touched once, for the reported numbers

A guard sits on the calibration step. The forest score is positively oriented by
construction -- a higher P(binding) is meant to mean a likelier binder -- but a Platt
fit on ~130 validation proteins can come back with a negative slope, which maps higher
scores to lower probabilities, so the best-ranked candidates fall below the probability
threshold and the binary calls run against the ranking.
AUC never sees this, because AUC is computed on the raw score. When the fitted slope is
negative the calibration is declared failed for that polymer: the calibrator is
discarded, no probability is reported, and the decision threshold falls back to a fixed
rule with no free parameters -- the raw score at the (1 - train-fold prevalence) quantile
of the validation scores, i.e. call the top prevalence-fraction positive. The polymer
still ships its ranking; it ships no calibrated probability. See GUARD below.

Proteins are allocated without splitting sequence clusters. No cluster spans
training, validation or test; this does not bound every cross-fold pairwise identity. The test fold is never used to fit
anything: not the forest, not the calibrator, not the threshold, not the univariate
comparator. Across seeds, test-AUC spread describes internal fold assignment and estimator
sensitivity on this reused dataset, not independent external-validation uncertainty.

    python -m pythia.train_models <polymer>
    python -m pythia.train_models --summarize [--bootstraps 100000]
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, matthews_corrcoef, roc_auc_score,
)

from pythia.data import ROOT
from pythia.seqsearch import (
    FEATURE_SET_KEYS, POLYMERS, build_features, build_feature_sets, feature_names, polymer_table,
)
from pythia.classifiers import build_classifiers
from pythia.seeds import MODEL_SEEDS, SPLIT_SEED
from pythia.nested import (
    _best_threshold, _cluster_bootstrap, _confusion_metrics, _holm,
)

OUT = ROOT / "results" / "trained_models"
MODELS = ROOT / "models"
FEATURES = "aac+pair"
MODEL = "random_forest"
N_FOLDS = 5


def split_roles(split_seed: int = SPLIT_SEED) -> tuple[int, int, list[int]]:
    """Which fold is test, which is validation, which three train."""
    test = int(split_seed) % N_FOLDS
    validation = (test + 1) % N_FOLDS
    train = [f for f in range(N_FOLDS) if f not in (test, validation)]
    return test, validation, train


def _univariate(x_train, y_train, x_test) -> tuple[np.ndarray, str, int]:
    """Best single feature chosen on the training fold alone, scored on test."""
    names = feature_names()
    best_index, best_auc, best_sign = 0, -np.inf, 1.0
    for index in range(x_train.shape[1]):
        auc = roc_auc_score(y_train, x_train[:, index])
        sign = 1.0 if auc >= 0.5 else -1.0
        oriented = max(auc, 1.0 - auc)
        if oriented > best_auc:
            best_index, best_auc, best_sign = index, float(oriented), sign
    return best_sign * x_test[:, best_index], names[best_index], int(best_sign)


def calibrate(validation_raw: np.ndarray, y_validation: np.ndarray,
              train_prevalence: float) -> dict:
    """Fit Platt calibration on the validation fold and choose an MCC threshold.

    A negative slope reverses the order of the raw binding scores. For those
    runs the raw scores are retained for ranking and no probabilities are reported.
    The decision threshold is the quantile of raw validation scores corresponding
    to the binding prevalence in the training folds. These runs are ineligible
    for release.
    """
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", random_state=0)
    calibrator.fit(validation_raw.reshape(-1, 1), y_validation)
    slope = float(calibrator.coef_[0, 0])
    if slope >= 0.0:
        validation_probability = calibrator.predict_proba(
            validation_raw.reshape(-1, 1))[:, 1]
        threshold, validation_mcc = _best_threshold(
            y_validation, validation_probability)
        return {"calibrator": calibrator, "threshold": float(threshold),
                "threshold_scale": "probability", "calibration_guard": None,
                "platt_slope": slope, "discarded_platt_slope": None,
                "validation_mcc_at_threshold": float(validation_mcc)}

    threshold = float(np.quantile(validation_raw, 1.0 - train_prevalence))
    validation_call = (validation_raw >= threshold).astype(int)
    validation_mcc = (float(matthews_corrcoef(y_validation, validation_call))
                      if 0 < validation_call.sum() < len(validation_call) else 0.0)
    return {"calibrator": None, "threshold": threshold,
            "threshold_scale": "raw_score",
            "calibration_guard": "prevalence_quantile",
            "platt_slope": None, "discarded_platt_slope": slope,
            "validation_mcc_at_threshold": validation_mcc}


def apply_calibration(fit: dict, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probability and call for a set of raw scores. NaN probability when guarded."""
    if fit["calibrator"] is None:
        return (np.full(len(raw), np.nan),
                (raw >= fit["threshold"]).astype(int))
    probability = fit["calibrator"].predict_proba(raw.reshape(-1, 1))[:, 1]
    return probability, (probability >= fit["threshold"]).astype(int)


def fit_release(polymer, table, x, raw_x, *, split_seed, model_seed):
    """Fit one forest and determine its calibration and threshold from validation only."""
    y = table.label.astype(int).values
    folds = table.sequence_fold.astype(int).values
    groups = table.group_id.astype(str).values

    test_fold, validation_fold, train_folds = split_roles(split_seed)
    is_train = np.isin(folds, train_folds)
    is_validation = folds == validation_fold
    is_test = folds == test_fold

    # One model. Not an ensemble over seeds, not an average: the artifact that ships.
    estimator = clone(build_classifiers(model_seed)[MODEL][0])
    estimator.fit(x[is_train], y[is_train])

    validation_raw = estimator.predict_proba(x[is_validation])[:, 1]
    test_raw = estimator.predict_proba(x[is_test])[:, 1]

    fit = calibrate(validation_raw, y[is_validation], float(y[is_train].mean()))
    calibrator, threshold = fit["calibrator"], fit["threshold"]
    validation_mcc = fit["validation_mcc_at_threshold"]
    test_probability, test_call = apply_calibration(fit, test_raw)

    univariate, univariate_feature, univariate_sign = _univariate(
        raw_x[is_train], y[is_train], raw_x[is_test])

    bundle = {"estimator": estimator, "calibrator": calibrator, "threshold": threshold,
          "threshold_scale": fit["threshold_scale"],
          "calibration_guard": fit["calibration_guard"],
          "platt_slope": fit["platt_slope"],
          "discarded_platt_slope": fit["discarded_platt_slope"],
          "features": FEATURES, "model": MODEL, "polymer": polymer,
          "split_seed": split_seed, "model_seed": model_seed,
          "test_fold": test_fold, "validation_fold": validation_fold,
          "train_folds": train_folds}

    predictions = pd.DataFrame({
        "protein_id": table.protein_id.astype(str).values[is_test],
        "group_id": groups[is_test], "sequence_fold": folds[is_test],
        "y_true": y[is_test], "raw_score": test_raw,
        "probability": test_probability, "call": test_call,
        "threshold": threshold, "univariate_score": univariate,
    })

    details = {
        "polymer": polymer, "features": FEATURES, "model": MODEL,
        "split_seed": split_seed, "model_seed": model_seed,
        "test_fold": test_fold, "validation_fold": validation_fold,
        "train_folds": train_folds,
        "n_train": int(is_train.sum()), "n_validation": int(is_validation.sum()),
        "n_test": int(is_test.sum()),
        "train_prevalence": float(y[is_train].mean()),
        "validation_prevalence": float(y[is_validation].mean()),
        "test_prevalence": float(y[is_test].mean()),
        "validation_auc": float(roc_auc_score(y[is_validation], validation_raw)),
        "validation_mcc_at_threshold": float(validation_mcc),
        "threshold": float(threshold),
        "threshold_scale": fit["threshold_scale"],
        "calibration_guard": fit["calibration_guard"],
        "platt_slope": fit["platt_slope"],
        "discarded_platt_slope": fit["discarded_platt_slope"],
        "univariate_feature": univariate_feature,
        "univariate_sign": univariate_sign,
    }
    return bundle, predictions, details


def evaluate(polymer: str) -> Path:
    table = polymer_table(polymer)
    x = np.asarray(build_features(table.protein_id.values)[FEATURES], dtype=float)
    blocks = build_feature_sets(table.protein_id.astype(str).values)
    raw_x = np.hstack([blocks[name] for name in FEATURE_SET_KEYS]).astype(float)
    bundle, predictions, details = fit_release(
        polymer, table, x, raw_x, split_seed=SPLIT_SEED, model_seed=MODEL_SEEDS[0],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    dump(bundle, MODELS / f"{polymer}.joblib")
    path = OUT / f"test_{polymer}.csv"
    predictions.to_csv(path, index=False)
    (OUT / f"meta_{polymer}.json").write_text(json.dumps(details, indent=2) + "\n")
    slope = details.get("discarded_platt_slope")
    guard = f" GUARD=prevalence_quantile (discarded Platt slope {slope:+.4f})" if slope is not None else ""
    auc = roc_auc_score(predictions.y_true, predictions.raw_score)
    print(f"{polymer}: train={details['n_train']} val={details['n_validation']} "
          f"test={details['n_test']} val_AUC={details['validation_auc']:.4f} "
          f"test_AUC={auc:.4f}{guard} -> {path.relative_to(ROOT)}", flush=True)
    return path


def summarize(n_bootstrap: int = 100_000) -> Path:
    records = []
    for index, polymer in enumerate(POLYMERS):
        frame = pd.read_csv(OUT / f"test_{polymer}.csv",
                            dtype={"protein_id": str, "group_id": str})
        meta = json.loads((OUT / f"meta_{polymer}.json").read_text())
        y = frame.y_true.astype(int).values
        score = frame.raw_score.astype(float).values
        probability = frame.probability.astype(float).values
        calls = frame.call.astype(int).values
        univariate = frame.univariate_score.astype(float).values
        records.append({
            "polymer": polymer, "n_test": len(frame),
            "n_train": meta["n_train"], "n_validation": meta["n_validation"],
            "prevalence": float(y.mean()),
            "features": FEATURES, "model": MODEL,
            "validation_auc": meta["validation_auc"],
            "calibration_guard": meta.get("calibration_guard"),
            "auc": float(roc_auc_score(y, score)),
            "ap": float(average_precision_score(y, score)),
            # A guarded polymer ships no probability, so it has no Brier score.
            # Reporting one would mean scoring a number that is not a probability.
            "brier": (float("nan") if meta.get("calibration_guard")
                      else float(np.mean((probability - y) ** 2))),
            "univariate_auc": float(roc_auc_score(y, univariate)),
            "model_minus_univariate_auc": float(
                roc_auc_score(y, score) - roc_auc_score(y, univariate)),
            **_confusion_metrics(y, calls),
            **_cluster_bootstrap(y, score, univariate, calls,
                                 frame.group_id.astype(str).values,
                                 n_bootstrap=n_bootstrap, seed=9101 + index,
                                 description=f"trained model {polymer}", show_progress=False),
        })
    summary = pd.DataFrame(records)
    summary["p_holm_6_endpoints"] = _holm(summary.p_bootstrap_centered.values)
    summary["significant_holm_0_05"] = summary.p_holm_6_endpoints < 0.05
    summary["split_seed"] = SPLIT_SEED
    summary["model_seed"] = MODEL_SEEDS[0]
    guarded = summary.calibration_guard.notna().sum()
    if guarded:
        print(f"calibration guard fired on {guarded} of {len(summary)} polymers: "
              f"{', '.join(summary.polymer[summary.calibration_guard.notna()])} "
              f"ship a ranking and a prevalence-quantile threshold, not a probability",
              flush=True)
    summary["inference_method"] = (
        "one-sided centered cluster bootstrap of a single untouched test fold; "
        "model and threshold fitted on train and validation folds only; "
        "Holm correction across six pre-specified polymers")
    path = OUT / "inference.csv"
    summary.to_csv(path, index=False)
    print(summary[["polymer", "n_test", "validation_auc", "auc", "mcc",
                   "p_holm_6_endpoints", "significant_holm_0_05",
                   "calibration_guard"]]
          .round(4).to_string(index=False), flush=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("polymer", nargs="?", choices=POLYMERS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--bootstraps", type=int, default=100_000)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.bootstraps)
    elif args.polymer:
        evaluate(args.polymer)
    else:
        parser.error("give a polymer or --summarize")


if __name__ == "__main__":
    main()
