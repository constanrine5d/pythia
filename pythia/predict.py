"""Score new CBM sequences with the frozen polymer-specific models.

This is the end-user entry point. It takes amino-acid sequences and returns, for each
requested polymer, a calibrated probability of binding and a binary call.

The featurizer here is deliberately a standalone re-implementation that works from raw
sequence rather than from a protein_id lookup, so a user needs nothing but a FASTA file.
`selftest()` checks it reproduces `seqsearch.build_features` bitwise on the training set;
if that assertion ever fails, the released models are being fed different numbers from
the ones they were fitted on and the predictions are not trustworthy.

The probability is primarily a ranking score. Its calibration was assessed internally
on the development dataset and has not been externally validated, so it must not be
interpreted as a measured binding probability in a new experimental system. The
practical output is a shortlist for follow-up assays. `registry_trained_models.json` states the
validation and inference method used for each polymer.
"""
from pathlib import Path
from itertools import combinations
import hashlib, json, pathlib, sys
import joblib
import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'models'

AMINO = list('ACDEFGHIKLMNPQRSTVWY')
KD = dict(zip(AMINO, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                      1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
CHG = {a: 0.0 for a in AMINO}; CHG.update({'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.1})
AROM = {a: 0.0 for a in AMINO}; AROM.update({'F': 1, 'W': 1, 'Y': 1})
VOL = dict(zip(AMINO, [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7,
                       162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6]))
GROUPS = {'A': 'H', 'V': 'H', 'L': 'H', 'I': 'H', 'M': 'H', 'C': 'H',
          'S': 'P', 'T': 'P', 'N': 'P', 'Q': 'P',
          'K': '+', 'R': '+', 'H': '+', 'D': '-', 'E': '-',
          'F': 'R', 'W': 'R', 'Y': 'R', 'G': 'S', 'P': 'S'}
CLASSES = ['H', 'P', '+', '-', 'R', 'S']
POLYMERS = ['avicel', 'chitin', 'ldpe', 'pet', 'ps', 'starch']
# The web build exports polymers in this order and writes one row per sequence
# per polymer, sequence-major. The CSV here follows both so the two files line up
# row for row.
EXPORT_ORDER = ['avicel', 'ps', 'chitin', 'pet', 'starch', 'ldpe']
FEATURE_SET_KEYS = ['aac', 'phys', 'class', 'pair']
FEATURE_SET_COMBINATIONS = ['+'.join(c) for r in range(1, len(FEATURE_SET_KEYS) + 1)
                for c in combinations(FEATURE_SET_KEYS, r)]



def clean(seq):
    """Normalize one sequence and reject, rather than silently delete, bad symbols.

    Spaces and line breaks are harmless formatting and are removed. Every other
    character must be one of the twenty standard amino-acid codes. In particular,
    ambiguous residues (B/J/O/U/X/Z), stop symbols, digits and pasted FASTA headers
    raise a clear error instead of changing the sequence that is scored.
    """
    raw = str(seq)
    normalized = ''.join(character for character in raw.upper() if character.isspace() is False)
    invalid = sorted(set(normalized) - set(AMINO))
    if invalid:
        shown = ', '.join(repr(character) for character in invalid)
        raise ValueError(
            f'sequence contains non-standard amino-acid symbol(s): {shown}. '
            'Provide the CBM-domain sequence using only ACDEFGHIKLMNPQRSTVWY.'
        )
    if not normalized:
        raise ValueError('sequence is empty')
    return normalized


PROTPARAM_NAMES = [
    'molecular_weight', 'aromaticity', 'instability_index', 'isoelectric_point',
    'gravy', 'flexibility_mean', 'flexibility_sd', 'helix_fraction', 'turn_fraction',
    'sheet_fraction', 'charge_at_pH5', 'charge_at_pH7', 'charge_at_pH9']
PHYS_NAMES = PROTPARAM_NAMES + ['aromatic_gap_mean', 'aromatic_gap_sd']


def physicochemical_features(seq):
    """Return the fifteen Phys features from an isolated domain sequence."""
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


def featurize(sequences):
    """All 15 feature-set combinations, from raw sequence. Mirrors seqsearch.build_features.

    Kept as an independent implementation on purpose: this module is what an end user
    runs, and it must not depend on the training-time metadata table. selftest() below
    asserts the two agree bitwise on the training set.
    """
    aac, phys, cls, pair = [], [], [], []
    for raw in sequences:
        s = clean(raw)
        n = max(len(s), 1)
        aac.append([s.count(a) / n for a in AMINO] + [np.log(n)])
        phys.append(physicochemical_features(s))
        rr = [GROUPS.get(c, 'S') for c in s]
        cls.append([rr.count(c) / n for c in CLASSES])
        pair.append([sum(1 for k in range(len(rr) - 1) if rr[k] == a and rr[k + 1] == b)
                     / max(len(rr) - 1, 1) for a in CLASSES for b in CLASSES])
    B = {'aac': np.asarray(aac, np.float32), 'phys': np.asarray(phys, np.float32),
         'class': np.asarray(cls, np.float32), 'pair': np.asarray(pair, np.float32)}
    return {name: np.hstack([B[b] for b in name.split('+')]) for name in FEATURE_SET_COMBINATIONS}


def read_fasta(path):
    """Minimal FASTA reader. Returns (names, sequences)."""
    names, seqs, cur, buf = [], [], None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith('>'):
            if cur is not None:
                if not buf:
                    raise ValueError(f'FASTA record {cur!r} has no sequence')
                names.append(cur); seqs.append(''.join(buf))
            fields = line[1:].split()
            if not fields:
                raise ValueError('FASTA header is empty')
            cur, buf = fields[0], []
        elif line:
            if cur is None:
                raise ValueError('FASTA sequence data appears before the first header')
            buf.append(line)
    if cur is not None:
        if not buf:
            raise ValueError(f'FASTA record {cur!r} has no sequence')
        names.append(cur); seqs.append(''.join(buf))
    if not names:
        raise ValueError('FASTA file contains no records')
    duplicates = pd.Series(names)[pd.Series(names).duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(f'FASTA identifiers are not unique: {duplicates[:5]}')
    # Validate immediately so malformed input fails before any model is loaded.
    seqs = [clean(sequence) for sequence in seqs]
    return names, seqs


NAMES = {'avicel': ('Avicel', 'Crystalline cellulose'),
         'chitin': ('Chitin', 'Insoluble polysaccharide'),
         'ldpe': ('LDPE', 'Low-density polyethylene'),
         'pet': ('PET', 'Polyethylene terephthalate'),
         'ps': ('PS', 'Polystyrene'),
         'starch': ('Starch', 'Soluble polysaccharide')}


def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load(polymer):
    """Load a released single-estimator bundle with the prediction API keys."""
    bundle = joblib.load(MODELS / f'{polymer}.joblib')
    return {**bundle,
            'estimators': [bundle['estimator']],
            'feature_set': bundle['features'],
            'model_name': bundle['model']}


def registry():
    return json.loads((MODELS / 'registry_trained_models.json').read_text())


def manifest():
    """The same record the web build exports, derived from the same inputs.

    Both are computed from models/*.joblib, the registry and data/metadata.csv, so
    the CSV this module writes and the one the site downloads carry identical values
    without either depending on the other.
    """
    reg = registry()
    lengths = pd.read_csv(ROOT / 'data' / 'metadata.csv',
                          dtype={'protein_id': str}).sequence.str.len()
    polymer_models = []
    for polymer in POLYMERS:
        record = reg['models'][polymer]
        bundle = joblib.load(MODELS / f'{polymer}.joblib')
        guard = bundle.get('calibration_guard')
        polymer_models.append({
            'id': polymer, 'name': NAMES[polymer][0],
            'description': NAMES[polymer][1],
            'sourceSha256': record.get('sha256', _sha256(MODELS / f'{polymer}.joblib')),
            'run': record['run_id'], 'splitSeed': record['split_seed'],
            'modelSeed': record['model_seed'], 'nTrain': record['n_train'],
            'nValidation': record['n_validation'], 'nTest': record['n_test'],
            'threshold': record['threshold'],
            # A negative Platt slope maps higher scores to lower probabilities, so the
            # saved threshold would produce calls that run against the model's own
            # ranking. pythia.train_models.calibrate refuses such a fit: the guarded
            # polymer ships no calibrator, and its threshold sits on the raw score.
            'thresholdScale': bundle.get('threshold_scale', 'probability'),
            'calibrationGuard': guard,
            'discardedPlattSlope': bundle.get('discarded_platt_slope'),
            'selectedTestAuc': record['test_auc'],
            'selectedTestAucCI': record['test_auc_ci'],
            'campaignMeanAuc': record['campaign_mean_auc'],
            'campaignSdAuc': record['campaign_sd_auc'],
            'campaignRuns': record.get('rank_of_100') and 100})
    return {'schemaVersion': 1, 'name': 'Pythia', 'features': 'aac+pair',
            'nFeatures': 57, 'datasetSize': int(len(lengths)),
            'lengthRange': [int(lengths.min()), int(lengths.max())],
            'registrySha256': _sha256(MODELS / 'registry_trained_models.json'),
            'selectionRule': reg['selection_rule'], 'externalValidation': False,
            'endpoints': polymer_models}


def apply_calibrator(cal, raw):
    """Map raw scores to probabilities, whichever calibrator the artifact carries.

    Platt scaling is a LogisticRegression, whose `.predict` returns class labels rather
    than probabilities -- calling it here would silently turn the released probability
    into a 0/1 flag. Isotonic exposes `.predict` and means probability by it. Dispatch on
    the interface rather than assuming either.
    """
    if hasattr(cal, 'predict_proba'):
        return cal.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]
    return cal.predict(raw)


def _js_number(value):
    """Render a float the way JavaScript's String() does.

    Both languages emit the shortest representation that round-trips, but they differ
    on two details: JS drops the trailing '.0' on an integral value and does not
    zero-pad the exponent. Matching those keeps this file comparable with the web
    download character for character.
    """
    number = float(value)
    if number.is_integer() and abs(number) < 1e21:
        return str(int(number))
    return repr(number).replace('e-0', 'e-').replace('e+0', 'e+')


def _cell(value):
    """Quote one field exactly as inference.js does in the web build."""
    if value is None or (isinstance(value, float) and value != value):
        text = ''
    elif isinstance(value, (bool, np.bool_)):
        text = 'true' if value else 'false'
    elif isinstance(value, str):
        # Spreadsheet formula guard, matching the web download.
        text = "'" + value if value[:1] in ('=', '+', '-', '@', '\t', '\r') else value
    elif isinstance(value, (float, np.floating)):
        text = _js_number(value)
    else:
        text = str(value)
    return '"' + text.replace('"', '""') + '"'


def write_csv(frame, path):
    """Write the results file with the web build's quoting and line endings."""
    lines = [','.join(_cell(column) for column in frame.columns)]
    lines += [','.join(_cell(value) for value in row)
              for row in frame.itertuples(index=False, name=None)]
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        handle.write('\r\n'.join(lines))


def predict(sequences, polymers=POLYMERS, names=None, record=None):
    """Score sequences for each polymer, in the exact shape the web tool downloads.

    Ten columns, one row per sequence per polymer, ordered sequence-major with the
    polymers in EXPORT_ORDER, so a file written here and one downloaded from the site
    line up row for row. `score` is what orders a shortlist; `probability` and
    `threshold` are the saved decision, which is only as good as the calibration
    behind it. Where the calibration guard fired, `probability` is empty and the
    threshold is applied to the raw score instead.

    Everything constant for a model -- AUC, run id, seeds, hashes, split sizes,
    campaign statistics, the selection rule -- stays in the registry and manifest
    rather than being repeated on every row.
    """
    names = list(names) if names is not None else [f'seq{i + 1}' for i in range(len(sequences))]
    cleaned = [clean(sequence) for sequence in sequences]
    short = [names[i] for i, sequence in enumerate(cleaned) if len(sequence) < 20]
    if short:
        raise ValueError(f'sequences shorter than 20 residues cannot be scored: {short[:5]}')

    F = featurize(cleaned)
    record = record if record is not None else manifest()
    by_id = {e['id']: e for e in record['endpoints']}
    low, high = record['lengthRange']
    chosen = [polymer for polymer in EXPORT_ORDER if polymer in polymers]

    scored = {}
    for polymer in chosen:
        art = load(polymer)
        X = F[art['feature_set']]
        raw = np.mean([m.predict_proba(X)[:, 1] for m in art['estimators']], axis=0)
        if not np.isfinite(raw).all():
            raise RuntimeError(f'{polymer} model emitted invalid prediction values')
        if art['calibrator'] is None:
            # Guarded: no probability is defined, and the threshold is on the raw score.
            prob = None
            call = (raw >= art['threshold']).astype(int)
        else:
            prob = apply_calibrator(art['calibrator'], raw)
            if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
                raise RuntimeError(f'{polymer} model emitted invalid prediction values')
            call = (prob >= art['threshold']).astype(int)
        # ranks run within a polymer, best score first, ties broken by input order
        rank = {i: r + 1 for r, i in enumerate(sorted(range(len(raw)), key=lambda i: (-raw[i], i)))}
        scored[polymer] = (raw, prob, call, rank)

    rows = []
    for i, name in enumerate(names):
        for polymer in chosen:
            e = by_id[polymer]
            raw, prob, call, rank = scored[polymer]
            rows.append({
                'candidate': name,
                'sequence': cleaned[i],
                'length': len(cleaned[i]),
                'polymer': e['name'],
                'rank': rank[i],
                'score': float(raw[i]),
                'probability': None if prob is None else float(prob[i]),
                'threshold': e['threshold'],
                'prediction': 'binding' if call[i] else 'non-binding',
                'outside_training_range': not (low <= len(cleaned[i]) <= high),
            })
    return pd.DataFrame(rows)


def selftest(n=40):
    """The released featurizer must reproduce the one the models were fitted with."""
    sys.path.insert(0, str(ROOT))
    from pythia.seqsearch import build_features, polymer_table
    tab = polymer_table('avicel').head(n)
    meta = pd.read_csv(ROOT / 'data' / 'metadata.csv',
                       dtype={'protein_id': str}).set_index('protein_id')
    ref = build_features(tab.protein_id.values)
    got = featurize([meta.loc[p, 'sequence'] for p in tab.protein_id.values])
    for k in ref:
        assert np.array_equal(ref[k], got[k]), f'featurizer drift in {k}'
    print(f'selftest passed: all {len(ref)} feature sets bitwise identical '
          f'on {n} proteins')
    return True


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description='Score CBM sequences for polymer binding.',
        epilog='examples:\n'
               '  python -m pythia.predict in.fasta                     # all six polymers\n'
               '  python -m pythia.predict in.fasta --polymer chitin\n'
               '  python -m pythia.predict in.fasta --polymer chitin ps -o out.csv',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fasta', help='FASTA file of CBM domain sequences')
    ap.add_argument('-o', '--out', default='pythia_predictions.csv')
    ap.add_argument('-p', '--polymer', '--polymers', nargs='+', default=['all'],
                    choices=POLYMERS + ['all'], metavar='POLYMER',
                    help='one or more of ' + ', '.join(POLYMERS) + ', or all (default). '
                         + '; '.join(f'{k} = {v[1].lower()}' for k, v in NAMES.items()))
    a = ap.parse_args()
    chosen = POLYMERS if 'all' in a.polymer else [p for p in POLYMERS if p in a.polymer]

    names, seqs = read_fasta(a.fasta)
    record = manifest()
    frame = predict(seqs, chosen, names, record)
    write_csv(frame, a.out)
    print(f'scored {len(names)} sequence(s) for {len(chosen)} polymer(s) -> {a.out}')

    # Rank order is the usable output. Where the calibration guard fired there is no
    # calibrated value at all and the threshold is a fixed prevalence rule, so say which
    # polymers those are rather than letting the call column look equally trustworthy
    # everywhere.
    guarded = sorted(e['name'] for e in record['endpoints']
                     if e['calibrationGuard'] and e['id'] in chosen)
    if guarded:
        print(', '.join(guarded) + ': the validation fold produced a reversed '
              'calibration, which was discarded. probability is empty and the threshold '
              'is applied to the ranking score at the training prevalence. '
              'Use score to shortlist; treat prediction as indicative.')
    print('Scores prioritize experiments. They do not establish binding.')


if __name__ == '__main__':
    main()
