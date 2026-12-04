"""Interpretable surface descriptors.

With ~650 proteins per endpoint, a 341k-parameter network has about 500 parameters per
example and overfits within a few epochs. A compact, mechanistically motivated feature
set is a better match to the data size — and it lets the central hypothesis be tested
directly rather than inferred from a black box.

Three families, per channel:

  distribution : where the values sit (mean, sd, percentiles, tail fractions)
  patchiness   : Moran's I spatial autocorrelation, and connected-patch geometry.
                 This is the spatial-arrangement hypothesis reduced to a few numbers:
                 is a property clustered into contiguous patches, or scattered?
  cross-channel: co-localization of pairs of properties on the surface

Type-A CBMs are thought to bind flat crystalline faces through contiguous apolar
patches, so patch size, patch compactness and hydrophobic autocorrelation are the
features that hypothesis actually predicts should matter.
"""
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CHANNELS = ['electrostatics', 'kyte_doolittle', 'stickiness', 'wimley_white', 'relief']
PCTS = (10, 25, 50, 75, 90)


def _morans_i(field, mask):
    """Spatial autocorrelation on the lat-lon grid, 4-neighbor contiguity.

    +1 means the property forms smooth contiguous patches, 0 means it is scattered
    at random across the surface, negative means neighboring cells anti-correlate.
    """
    v = np.where(mask, field, np.nan)
    mu = np.nanmean(v)
    d = np.where(mask, field - mu, 0.0)
    num = w = 0.0
    for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        rolled = np.roll(d, shift, axis=axis)
        rmask = np.roll(mask, shift, axis=axis)
        both = mask & rmask
        num += float((d[both] * rolled[both]).sum())
        w += float(both.sum())
    den = float((d[mask] ** 2).sum())
    if den <= 0 or w <= 0:
        return 0.0
    return (mask.sum() / w) * (num / den)


def _patches(field, mask, quantile):
    """Geometry of the top-quantile region: how many patches, how big, how compact."""
    if mask.sum() < 20:
        return [0.0, 0.0, 0.0, 0.0]
    thr = np.quantile(field[mask], quantile)
    hot = (field >= thr) & mask
    if hot.sum() == 0:
        return [0.0, 0.0, 0.0, 0.0]
    lab, n = ndimage.label(hot, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]
    sizes = np.bincount(lab.ravel())[1:].astype(float)
    largest = sizes.max() / mask.sum()
    frac_in_largest = sizes.max() / sizes.sum()
    # perimeter of the largest patch, as a compactness proxy
    big = lab == (int(np.argmax(sizes)) + 1)
    per = 0.0
    for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        per += float((big & ~np.roll(big, shift, axis=axis)).sum())
    compact = (sizes.max() / max(per, 1.0))
    return [float(n) / mask.sum() * 100.0, largest, frac_in_largest, compact]


def describe_one(tensor):
    """One protein -> one feature vector. Descriptors are averaged over the views."""
    views = tensor.shape[0]
    per_view = []
    for v in range(views):
        t = tensor[v]
        mask = np.any(t != 0, axis=0)
        if mask.sum() < 20:
            continue
        f = [mask.mean()]                                     # how much surface is occupied
        for c in range(t.shape[0]):
            x = t[c]
            vals = x[mask]
            f += [vals.mean(), vals.std()]
            f += list(np.percentile(vals, PCTS))
            f += [float((vals > vals.mean() + vals.std()).mean()),
                  float((vals < vals.mean() - vals.std()).mean())]
            f.append(_morans_i(x, mask))                      # patchiness
            f += _patches(x, mask, 0.80)                      # top-20% patch geometry
            f += _patches(x, mask, 0.95)                      # top-5% patch geometry
        # co-localization of property pairs on the surface
        for i in range(t.shape[0]):
            for j in range(i + 1, t.shape[0]):
                a, b = t[i][mask], t[j][mask]
                sa, sb = a.std(), b.std()
                f.append(float(np.mean((a - a.mean()) * (b - b.mean()) / (sa * sb))
                               if sa > 0 and sb > 0 else 0.0))
        per_view.append(f)
    return np.asarray(per_view, dtype=np.float32).mean(0)


def feature_names():
    names = ['occupied_fraction']
    for c in CHANNELS:
        names += [f'{c}_mean', f'{c}_sd']
        names += [f'{c}_p{p}' for p in PCTS]
        names += [f'{c}_frac_high', f'{c}_frac_low', f'{c}_morans_i']
        for q in ('q80', 'q95'):
            names += [f'{c}_{q}_n_patches', f'{c}_{q}_largest_frac',
                      f'{c}_{q}_in_largest', f'{c}_{q}_compactness']
    for i in range(len(CHANNELS)):
        for j in range(i + 1, len(CHANNELS)):
            names.append(f'colocal_{CHANNELS[i]}_{CHANNELS[j]}')
    return names


def build(protein_ids, source='surfmaps_cube', cache=True):
    from pythia.train import DATA
    cp = DATA / f'.descriptors_{source}.npz'
    if cache and cp.exists():
        z = np.load(cp, allow_pickle=True)
        have = {p: i for i, p in enumerate(z['ids'])}
        if all(p in have for p in protein_ids):
            return z['X'][[have[p] for p in protein_ids]], list(z['names'])
    ids, rows = [], []
    for pid in protein_ids:
        t = np.load(DATA / source / f'{pid}.npy').astype(np.float32)
        if t.shape[1] == 6:
            t = np.delete(t, 0, axis=1)
        rows.append(describe_one(t)); ids.append(pid)
    X = np.stack(rows)
    names = feature_names()
    if cache:
        np.savez_compressed(cp, X=X, ids=np.array(ids), names=np.array(names))
    return X, names


if __name__ == '__main__':
    from pythia.train import endpoint_table
    import time
    t = endpoint_table('ldpe')
    t0 = time.time()
    X, names = build(t.protein_id.values[:40], cache=False)
    print(f'{X.shape[1]} features from {X.shape[0]} proteins in {time.time()-t0:.1f}s')
    assert len(names) == X.shape[1], (len(names), X.shape[1])
    print('all finite:', bool(np.isfinite(X).all()))
    print('example features:', names[:6], '...', names[-3:])
