"""Deterministic sequence features used by the benchmark and released predictors."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
POLYMERS = ['avicel', 'chitin', 'ldpe', 'pet', 'ps', 'starch']
AMINO = list('ACDEFGHIKLMNPQRSTVWY')
# Six residue classes are used for both fractions and ordered adjacent pairs.
GROUPS = {'A': 'H','V': 'H','L': 'H','I': 'H','M': 'H','C': 'H',
          'S': 'P','T': 'P','N': 'P','Q': 'P',
          'K': '+','R': '+','H': '+', 'D': '-','E': '-',
          'F': 'R','W': 'R','Y': 'R', 'G': 'S','P': 'S'}
CLASSES = ['H', 'P', '+', '-', 'R', 'S']


def polymer_table(polymer):
    f = pd.read_csv(DATA.parent / 'figure-build/data/outer_folds.csv', dtype={'protein_id': str, 'group_id': str})
    t = f[f.polymer == polymer].reset_index(drop=True)
    assert t.protein_id.is_unique
    return t


PROTPARAM_NAMES = [
    'molecular_weight', 'aromaticity', 'instability_index', 'isoelectric_point',
    'gravy', 'flexibility_mean', 'flexibility_sd', 'helix_fraction', 'turn_fraction',
    'sheet_fraction', 'charge_at_pH5', 'charge_at_pH7', 'charge_at_pH9']
PHYS_NAMES = PROTPARAM_NAMES + ['aromatic_gap_mean', 'aromatic_gap_sd']

FEATURE_LABELS = {
    **{f'aa_{a}': f'{a}%' for a in AMINO},
    'log_length': 'ln(L)',
    'molecular_weight': 'MW',
    'aromaticity': 'Arom%',
    'instability_index': 'II',
    'isoelectric_point': 'pI',
    'gravy': 'GRAVY',
    'flexibility_mean': 'Flex mean',
    'flexibility_sd': 'Flex STD',
    'helix_fraction': 'Helix%',
    'turn_fraction': 'Turn%',
    'sheet_fraction': 'Sheet%',
    'charge_at_pH5': 'q₅',
    'charge_at_pH7': 'q₇',
    'charge_at_pH9': 'q₉',
    'aromatic_gap_mean': 'Arom gap mean',
    'aromatic_gap_sd': 'Arom gap STD',
    **{f'frac_{c}': f"Class {c.replace('-', '−')}%" for c in CLASSES},
    **{f'di_{a}{b}': f'({a} → {b})%'.replace('-', '−') for a in CLASSES for b in CLASSES},
}


def physicochemical_features(seq):
    """Return thirteen ProteinAnalysis features and two aromatic-gap summaries."""
    a = ProteinAnalysis(seq)
    flex = a.flexibility()
    flex = np.asarray(flex) if len(flex) else np.zeros(1)
    helix, turn, sheet = a.secondary_structure_fraction()
    arom_pos = [i for i, c in enumerate(seq) if c in 'FWY']
    gaps = np.diff(arom_pos) if len(arom_pos) > 1 else np.array([0.0])
    return [a.molecular_weight(), a.aromaticity(), a.instability_index(),
            a.isoelectric_point(), a.gravy(), flex.mean(), flex.std(),
            helix, turn, sheet,
            a.charge_at_pH(5.0), a.charge_at_pH(7.0), a.charge_at_pH(9.0),
            gaps.mean(), gaps.std()]


FEATURE_SET_KEYS = ['aac', 'phys', 'class', 'pair']
FEATURE_NAMES_BY_SET = {
    'aac':   [f'aa_{a}' for a in AMINO] + ['log_length'],
    'phys':  list(PHYS_NAMES),
    'class': [f'frac_{c}' for c in CLASSES],
    'pair':  [f'di_{a}{b}' for a in CLASSES for b in CLASSES],
}
FEATURE_SET_SIZES = {b: len(n) for b, n in FEATURE_NAMES_BY_SET.items()}


def feature_names(featureset='aac+phys+class+pair'):
    """Column names for any of the 15 sets, in the order build_features concatenates."""
    return [n for b in featureset.split('+') for n in FEATURE_NAMES_BY_SET[b]]


def feature_set_combinations():
    """The 15 non-empty feature-set combinations, ordered by size then by feature set."""
    return ['+'.join(c) for r in range(1, len(FEATURE_SET_KEYS) + 1)
            for c in combinations(FEATURE_SET_KEYS, r)]


def build_feature_sets(protein_ids):
    """Build AAC (21), Phys (15), Class (6) and Pair (36) arrays in dataset order."""
    meta = pd.read_csv(DATA / 'metadata.csv', dtype={'protein_id': str}).set_index('protein_id')
    aac, phys, cls, pair = [], [], [], []
    for pid in protein_ids:
        s = ''.join(c for c in str(meta.loc[pid, 'sequence']).strip().upper() if c in AMINO)
        n = max(len(s), 1)
        aac.append([s.count(a) / n for a in AMINO] + [np.log(n)])
        phys.append(physicochemical_features(s))
        rr = [GROUPS.get(c, 'S') for c in s]
        cls.append([rr.count(c) / n for c in CLASSES])
        pair.append([sum(1 for k in range(len(rr) - 1) if rr[k] == a and rr[k + 1] == b)
                     / max(len(rr) - 1, 1) for a in CLASSES for b in CLASSES])
    B = {'aac': np.asarray(aac, np.float32), 'phys': np.asarray(phys, np.float32),
         'class': np.asarray(cls, np.float32), 'pair': np.asarray(pair, np.float32)}
    for k, v in B.items():
        assert v.shape[1] == FEATURE_SET_SIZES[k], f'{k}: {v.shape[1]} != {FEATURE_SET_SIZES[k]}'
    return B


def build_features(protein_ids):
    """Concatenate the feature sets for all fifteen non-empty combinations."""
    B = build_feature_sets(protein_ids)
    return {name: np.hstack([B[b] for b in name.split('+')]) for name in feature_set_combinations()}


CLASS_LABEL = {'H': 'apolar', 'P': 'polar', '+': 'positive', '-': 'negative',
               'R': 'aromatic', 'S': 'glycine / proline'}


def write_features_doc(path):
    """Write current feature definitions using the implemented names and counts."""
    lines = ['# Sequence feature sets', '',
             'All features use isolated CBM-domain sequences. No structure, surface,',
             'alignment or database-derived features are used.', '',
             'The benchmark evaluates all fifteen non-empty combinations of four feature sets.', '',
             '## Feature sets', '',
             '| feature set | features | definition |', '|---|---:|---|']
    definitions = {
        'aac': '20 standard amino-acid fractions and natural-log domain length',
        'phys': '13 ProteinAnalysis features and two aromatic-gap summaries',
        'class': 'Fractions over six residue classes',
        'pair': 'Frequencies of 36 ordered adjacent residue-class pairs',
    }
    for feature_set in FEATURE_SET_KEYS:
        lines.append(f'| `{feature_set}` | {FEATURE_SET_SIZES[feature_set]} | {definitions[feature_set]} |')
    lines += ['', '## Combinations', '', '| set | features |', '|---|---:|']
    for name in feature_set_combinations():
        lines.append(f'| `{name}` | {sum(FEATURE_SET_SIZES[b] for b in name.split("+"))} |')
    lines += ['', '## Phys features', '',
              'The first thirteen features use Biopython ProteinAnalysis:', '']
    lines += [f'- {FEATURE_LABELS[name]} (`{name}`)' for name in PROTPARAM_NAMES]
    lines += ['', 'Two additional summaries use gaps between successive F, W and Y residues:', '']
    lines += [f'- {FEATURE_LABELS[name]} (`{name}`)' for name in PHYS_NAMES[len(PROTPARAM_NAMES):]]
    lines += ['', 'Gap summaries are zero when fewer than two aromatic residues are present.',
              'Feature relationships with composition and length can produce redundancy;',
              'including a feature does not establish independent biological information.', '',
              '## Reduced alphabet', '', '| class | glyph | residues |', '|---|---|---|']
    for label in CLASSES:
        residues = ' '.join(a for a in AMINO if GROUPS[a] == label)
        lines.append(f'| {CLASS_LABEL[label]} | `{label}` | {residues} |')
    lines += ['', 'Class fractions can be reconstructed by summing amino-acid fractions.',
              'Pair frequencies divide ordered adjacent-pair counts by domain length minus one.',
              'Using six classes gives 36 pair features instead of 400 amino-acid pairs.',
              'Pair features encode local order; aromatic-gap summaries also capture spacing.', '',
              '## Interpretation', '',
              'Matched benchmark comparisons estimate descriptive performance differences',
              'when a feature set is added to the same architecture and polymer. The seven non-empty',
              'contexts for each addition are averaged in the marginal comparison.',
              'These comparisons do not establish feature-set equivalence or causal effects.', '']
    Path(path).write_text('\n'.join(lines))
    return path
