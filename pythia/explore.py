"""Descriptive family binding rates and grouped single-feature test AUCs."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pythia.seqsearch import POLYMERS, build_features, feature_names, polymer_table

ROOT = Path(__file__).resolve().parent.parent
FAMILIES = ('CBM2', 'CBM3', 'CBM10', 'CBM64')
FEATURE_SET = 'aac+phys+class+pair'


def compute():
    metadata = pd.read_csv(ROOT / 'data/metadata.csv', dtype={'protein_id': str})
    family = metadata.set_index('protein_id').cbm_family
    rates, single_features = [], []
    names = feature_names(FEATURE_SET)
    for polymer in POLYMERS:
        table = polymer_table(polymer)
        labels = table.label.to_numpy(dtype=int)
        folds = table.sequence_fold.to_numpy()
        families = family.loc[table.protein_id].to_numpy()
        for name in FAMILIES:
            observed = labels[families == name]
            rates.append({
                'polymer': polymer, 'family': name, 'n': len(observed),
                'binding': int(observed.sum()), 'rate': observed.mean(),
            })

        features = build_features(table.protein_id.to_numpy())[FEATURE_SET]
        for name, values in zip(names, features.T):
            values = np.asarray(values, dtype=float)
            scores = np.empty_like(values)
            for fold in sorted(set(folds)):
                test = folds == fold
                direction = 1 if roc_auc_score(labels[~test], values[~test]) >= 0.5 else -1
                scores[test] = direction * values[test]
            single_features.append({
                'polymer': polymer, 'feature': name, 'n': len(labels),
                'auc_oof': roc_auc_score(labels, scores),
            })
    return pd.DataFrame(rates), pd.DataFrame(single_features)


if __name__ == '__main__':
    output = ROOT / 'results/exploratory'
    output.mkdir(parents=True, exist_ok=True)
    family_rates, feature_aucs = compute()
    family_rates.to_csv(output / 'family_binding_rates.csv', index=False)
    feature_aucs.to_csv(output / 'single_feature_auc.csv', index=False)
