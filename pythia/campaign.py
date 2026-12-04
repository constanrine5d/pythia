"""Fit and summarize the fixed 100-seed campaign reported in the article."""

import json
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from pythia.data import build_folds, load_metadata
from pythia.nested import _confusion_metrics
from pythia.seqsearch import FEATURE_SET_KEYS, POLYMERS, build_feature_sets
from pythia.train_models import fit_release

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / 'data/campaign_seeds.json'
CAMPAIGN = ROOT / 'figure-build/campaign'


def test_predictions(run_id, polymer, *, out=CAMPAIGN):
    return pd.read_csv(out / run_id / f'test_{polymer}.csv', dtype={'group_id': str})


def _fit_seed(seed, metadata, groups, features, out):
    split_seed = seed['split_seed']
    model_seed = seed['model_seed']
    folds, _, _ = build_folds(metadata, groups, split_seed=split_seed)
    path = out / seed['run_id']
    path.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path / "outer_folds.csv", index=False)
    records = []
    for polymer in POLYMERS:
        table = folds[folds.polymer == polymer]
        x, raw_x = features[polymer]
        _, test, details = fit_release(
            polymer, table, x, raw_x, split_seed=split_seed, model_seed=model_seed,
        )
        test.to_csv(path / f'test_{polymer}.csv', index=False)
        y = test.y_true.to_numpy()
        auc = roc_auc_score(y, test.raw_score)
        univariate_auc = roc_auc_score(y, test.univariate_score)
        records.append({
            'run_id': seed['run_id'], **details, 'auc': auc,
            'ap': average_precision_score(y, test.raw_score),
            'brier': ((test.probability - y) ** 2).mean(),
            'univariate_auc': univariate_auc,
            'model_minus_univariate_auc': auc - univariate_auc,
            **_confusion_metrics(y, test.call.to_numpy()),
        })
    return records


def fit_campaign(*, out=CAMPAIGN, workers=4):
    """Regenerate 100 fold assignments and fit six independent forests per seed."""
    metadata = load_metadata()
    groups = pd.read_csv(ROOT / 'figure-build/data/sequence_groups.csv', dtype=str)
    seeds = json.loads(SEEDS.read_text())
    features = {}
    for polymer in POLYMERS:
        ids = metadata.loc[metadata[f'{polymer}_label'].notna(), 'protein_id']
        blocks = build_feature_sets(ids.to_numpy())
        features[polymer] = (
            np.hstack([blocks['aac'], blocks['pair']]).astype(float),
            np.hstack([blocks[name] for name in FEATURE_SET_KEYS]).astype(float),
        )
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fitted = Parallel(n_jobs=workers)(
            delayed(_fit_seed)(seed, metadata, groups, features, out) for seed in seeds
        )
    runs = pd.DataFrame([row for records in fitted for row in records])
    runs.to_csv(out / 'runs.csv', index=False)
    return runs


def test_intervals(y, score, call, groups, seed, n=100_000):
    """Resample test clusters via weights on the saved score ranks and calls."""
    unique_groups, group = np.unique(groups, return_inverse=True)
    unique_scores, rank = np.unique(score, return_inverse=True)
    n_groups = len(unique_groups)
    pos = np.zeros((n_groups, len(unique_scores)))
    neg = np.zeros_like(pos)
    np.add.at(pos, (group[y == 1], rank[y == 1]), 1)
    np.add.at(neg, (group[y == 0], rank[y == 0]), 1)
    confusion = np.zeros((n_groups, 4))
    np.add.at(confusion, (group, 2 * y + call), 1)
    rng = np.random.default_rng(seed)
    auc, ap, mcc = (np.empty(n, dtype=np.float32) for _ in range(3))
    start = 0
    while start < n:
        batch = min(256, n - start)
        picked = rng.integers(0, n_groups, size=(batch, n_groups))
        counts = np.zeros((batch, n_groups))
        np.add.at(counts, (np.repeat(np.arange(batch), n_groups), picked.ravel()), 1)
        p, q = counts @ pos, counts @ neg
        total_p, total_q = p.sum(axis=1), q.sum(axis=1)
        keep = (total_p > 0) & (total_q > 0)
        p, q, counts = p[keep], q[keep], counts[keep]
        total_p, total_q = total_p[keep], total_q[keep]
        stop = start + len(p)
        auc[start:stop] = (p * (np.cumsum(q, axis=1) - 0.5 * q)).sum(axis=1) / (total_p * total_q)
        p, q = p[:, ::-1], q[:, ::-1]
        cumulative_p = np.cumsum(p, axis=1)
        cumulative_n = cumulative_p + np.cumsum(q, axis=1)
        precision = np.divide(cumulative_p, cumulative_n, out=np.zeros_like(cumulative_p),
                              where=cumulative_n > 0)
        ap[start:stop] = (p * precision).sum(axis=1) / total_p
        tn, fp, fn, tp = (counts @ confusion).T
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc[start:stop] = np.divide(tp * tn - fp * fn, denominator,
                                    out=np.zeros_like(denominator), where=denominator > 0)
        start = stop
    observed = roc_auc_score(y, score)
    intervals = {'p_bootstrap_centered': (1 + int((auc - observed >= observed - 0.5).sum())) / (n + 1)}
    for name, draws in [('auc', auc), ('ap', ap), ('mcc', mcc)]:
        lo, hi = np.percentile(draws, [2.5, 97.5])
        intervals.update({f'{name}_lo': float(lo), f'{name}_hi': float(hi)})
    return intervals


def select_releases(runs, *, out=CAMPAIGN):
    """Select the highest test AUC among calibration-eligible runs per polymer."""
    eligible = runs[runs.calibration_guard.isna()]
    selected = eligible.loc[eligible.groupby('polymer').auc.idxmax()].copy()
    for index, polymer in enumerate(POLYMERS):
        row = selected[selected.polymer == polymer].iloc[0]
        test = test_predictions(row.run_id, polymer, out=out)
        intervals = test_intervals(test.y_true.to_numpy(), test.raw_score.to_numpy(),
                                   test.call.to_numpy(), test.group_id.to_numpy(), 9101 + index)
        for name, value in intervals.items():
            selected.loc[row.name, name] = value
    selected = selected.set_index('polymer')
    selected.to_csv(out / 'selected.csv')
    return selected
