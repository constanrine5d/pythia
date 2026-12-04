"""Generate sequence-analysis figures from the frozen result tables.

Analysis filenames are stable identifiers. Publication numbering and panel
compositions are recorded in publication/figure_placement.json. The fold-design
schematic is generated separately by pythia.figures_svg.
"""
from pathlib import Path
import json, os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.transforms as mtransforms
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Patch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pythia.seqsearch import FEATURE_LABELS
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get('PYTHIA_FIGURE_OUT', ROOT / 'publication/figures'))
OUT.mkdir(parents=True, exist_ok=True)
GROUPED = Path(os.environ.get('PYTHIA_GROUPED_RESULTS', ROOT / 'figure-build/grouped_evaluation'))
DATA = ROOT / 'data'
DERIVED = ROOT / 'figure-build/data'

BLUE, SKY, GREEN, ORANGE, VERM, PURPLE = '#0072B2', '#56B4E9', '#009E73', '#E69F00', '#D55E00', '#CC79A7'
SITE_PURPLE = '#5D69B1'      # indigo (slate blue); the release-diamond color of Figures 1 and 6
INK, MID, LIGHT, PALE = '#202124', '#6B7280', '#D1D5DB', '#F3F4F6'
# Model-family palette. Chosen by a search over candidate colors (browns excluded so that no two
# families look alike) so that every pair of the nine families keeps a CIELAB distance of at least
# 19 under normal vision and under simulated deuteranopia, protanopia and tritanopia (Machado et al.
# 2009 matrices, full severity).
MODEL_FAMILY_COLORS = {'linear': '#455A64', 'naive_bayes': '#2E8B57', 'discriminant': '#CC79A7',
                       'instance': '#80BA5A', 'svm': '#F2B701', 'tree': '#D55E00',
                       'ensemble': '#56B4E9', 'boosting': '#8B5CF6', 'neural': '#9C27B0'}
FAMILY_LABEL = {'linear': 'Linear', 'naive_bayes': 'Naive Bayes', 'discriminant': 'Discriminant',
                'instance': 'Instance-based', 'svm': 'SVM', 'tree': 'Tree',
                'ensemble': 'Ensemble', 'boosting': 'Boosting', 'neural': 'Neural network'}
# Readable classifier names, shared by every figure (same wording as the Methods list)
MODEL_LABEL = {
    'logreg_l1': 'L1 logistic regression', 'logreg_l2': 'L2 logistic regression',
    'gaussian_nb': 'Gaussian naive Bayes', 'multinomial_nb': 'Multinomial naive Bayes',
    'bernoulli_nb': 'Bernoulli naive Bayes', 'lda': 'LDA', 'qda': 'QDA',
    'knn_5': 'kNN (k = 5)', 'knn_15': 'kNN (k = 15)',
    'svm_linear': 'Linear SVM', 'svm_rbf': 'RBF SVM', 'decision_tree': 'Decision tree',
    'random_forest': 'Random forest', 'extra_trees': 'Extra trees', 'adaboost': 'AdaBoost',
    'hist_gb': 'Histogram gradient boosting', 'xgboost': 'XGBoost', 'lightgbm': 'LightGBM',
    'catboost': 'CatBoost', 'voting_soft': 'Soft voting', 'stacking_lr': 'Stacking (logistic)',
    'mlp_1layer': 'MLP (1 layer)', 'mlp_2layer': 'MLP (2 layers)', 'mlp_3layer': 'MLP (3 layers)'}
# Feature sets, named as in the Methods
FEATURE_SET_TAGS = {'aac': 'AAC', 'phys': 'Phys', 'class': 'Class', 'pair': 'Pair'}
FEATURE_SET_LABELS = {'aac': 'Amino-acid composition (AAC)', 'phys': 'Physicochemical (Phys)',
              'class': 'Reduced-class fractions (Class)', 'pair': 'Adjacent class pairs (Pair)'}
# ── publication geometry: every manuscript figure is placed 177.8 mm (7.0 in) wide, so
# every canvas below is drawn at that width and the sizes here are the printed sizes.
PUB_W = 6.95
FS_PANEL, FS_TITLE, FS_LABEL, FS_TICK, FS_NOTE = 9.0, 7.6, 6.8, 6.4, 6.3
MIN_FONT = 6.0


def minus(s):
    """ASCII hyphen-minus before a digit becomes the typographic minus sign (U+2212)."""
    import re
    return re.sub(r'(?<![\w.])-(?=\d)', '−', str(s))


def sfmt(x, nd=3, plus=True):
    """Signed number with U+2212 for negatives."""
    return minus(f'{x:+.{nd}f}' if plus else f'{x:.{nd}f}')


mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 6.6, 'figure.dpi': 150, 'savefig.dpi': 600,
    'axes.labelsize': FS_LABEL, 'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_TICK, 'axes.unicode_minus': True,
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    # byte-reproducible output: without a fixed hashsalt matplotlib mints random
    # clip-path ids per run, so identical figures produce different SVG files
    'svg.hashsalt': 'pythia',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'patch.linewidth': 0.8})

LABEL = {'avicel': 'Avicel', 'chitin': 'Chitin', 'ldpe': 'LDPE',
         'pet': 'PET', 'ps': 'PS', 'starch': 'Starch'}
ORDER = ['avicel', 'chitin', 'ldpe', 'pet', 'ps', 'starch']
manifest = []

# the six-class reduced alphabet, and a color for each
CLASS_COL = {'H': '#F59E0B', 'P': '#10B981', '+': '#3B82F6',
             '-': '#EF4444', 'R': '#8B5CF6', 'S': '#9CA3AF'}
CLASS_MEMBERS = {'H': 'AVLIMC', 'P': 'STNQ', '+': 'KRH',
                 '-': 'DE', 'R': 'FWY', 'S': 'GP'}
TRIVIAL = ('random', 'all_positive', 'all_negative')


def load_benchmark():
    """Use the complete merged analysis, never a partial or newer shard.

    Publication figures must share one source. File timestamps cannot establish
    which fold assignment produced a table and must not select the figure's data.
    """
    return load_benchmark_cells()


def load_benchmark_cells():
    """Load all fixed setups and their mean over 20 outer evaluations."""
    f = GROUPED / 'all_models.csv'
    if not f.exists():
        raise FileNotFoundError(
            'all_models.csv not found — finish the grouped evaluation first.')
    b = pd.read_csv(f)
    b = b[~b.model.isin(TRIVIAL)].reset_index(drop=True)
    keys = ['polymer', 'features', 'model']
    if (len(b) != 2160 or b.duplicated(keys).any()
            or set(b.polymer) != set(ORDER)
            or not (b.groupby('polymer').size() == 360).all()
            or b.model.nunique() != 24 or b.features.nunique() != 15):
        raise ValueError('Publication figures require all 360 unique cells for each of six polymers.')
    return b


def load_outer_evaluations():
    return pd.concat([pd.read_csv(GROUPED / f'outer_metrics_{p}.csv') for p in ORDER], ignore_index=True)


# SVG and PDF embed a creation date by default, so a rebuilt-but-identical figure
# shows up as changed. Suppressing it makes `python -m pythia.figures` idempotent.
NO_DATE = {'svg': {'Date': None}, 'pdf': {'CreationDate': None}, 'png': {}}


def _small_text(fig, minimum=MIN_FONT):
    """Visible text objects set below the printed-size floor (empty strings ignored)."""
    from matplotlib.text import Text
    out = []
    for t in fig.findobj(Text):
        if t.get_text().strip() and t.get_visible() and t.get_fontsize() < minimum - 1e-6:
            out.append((round(t.get_fontsize(), 2), t.get_text()[:40]))
    return out


def save(fig, stem, desc):
    exts = ('png', 'svg') if os.environ.get('PYTHIA_NO_PDF') == '1' else ('png', 'pdf', 'svg')
    small = _small_text(fig)
    if small and os.environ.get('PYTHIA_FONT_AUDIT', '1') == '1':
        print(f'  note: {stem} has {len(small)} text items below {MIN_FONT} pt: {small[:4]}')
    for s in exts:
        fig.savefig(OUT / f'{stem}.{s}', bbox_inches='tight', pad_inches=0.06,
                    facecolor='white', dpi=600 if s == 'png' else None,
                    metadata=NO_DATE.get(s) or None)
    manifest.append(dict(figure=stem, description=desc))
    plt.close(fig)
    print(f'  wrote {stem}')


def panel_letter(ax, lab, y=1.13, x0=-0.055, dx=None, dy=5):
    if dx is None:
        ax.text(x0, y, lab, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight='bold', va='bottom')
    else:
        ax.annotate(lab, xy=(0, 1), xycoords='axes fraction', xytext=(-dx, dy),
                    textcoords='offset points', fontsize=FS_PANEL, fontweight='bold',
                    va='bottom', annotation_clip=False)


def hdr(ax, lab, title, y=1.13, x0=-0.055, dx=None, dy=5, gap=12.0):
    """Add a panel letter and title.

    With ``dx`` (points to the left of the axes edge) the letter and title are placed in
    absolute offsets so letters align across panels of different widths. Otherwise,
    ``y`` and ``x0`` specify positions as fractions of the axes.
    """
    if dx is None:
        ax.text(x0, y, lab, transform=ax.transAxes, fontsize=FS_PANEL, fontweight='bold',
                va='bottom')
        ax.text(x0 + 0.06, y, title, transform=ax.transAxes, fontsize=FS_TITLE,
                fontweight='bold', va='bottom')
        return
    kw = dict(xycoords='axes fraction', textcoords='offset points', va='bottom',
              annotation_clip=False)
    ax.annotate(lab, xy=(0, 1), xytext=(-dx, dy), fontsize=FS_PANEL, fontweight='bold',
                ha='left', **kw)
    ax.annotate(title, xy=(0, 1), xytext=(-dx + (gap if lab else 0), dy), fontsize=FS_TITLE,
                fontweight='bold', ha='left', **kw)


def is_arom(f):
    return (f in {'aa_F', 'aa_W', 'aa_Y', 'aromaticity',
                  'aromatic_gap_mean', 'aromatic_gap_sd', 'frac_R'}
            or (f.startswith('di_') and 'R' in f[3:]))


# ══════════════════════════════════════════════════════════════ 1 — framework
def figure_framework():
    """Figure 1 — The Pythia sequence-based workflow, homology control, candidate search, and web predictor."""
    try:
        from scripts.make_figure1_pipeline import build
        build()
    except Exception:
        import runpy
        gen_script = ROOT / 'pythia' / 'article' / 'framework.py'
        if gen_script.exists():
            runpy.run_path(str(gen_script), run_name='__main__')
    manifest.append({
        'figure': 'figure1_framework',
        'caption': 'The Pythia sequence-based workflow, homology control, candidate search, and web predictor.'
    })








def figure_dataset():
    """Figure 2 — binding labels by polymer and representation by CBM family."""
    fig = plt.figure(figsize=(PUB_W, 2.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.60, 1.0], wspace=0.48, left=0.075, right=0.985,
                          top=0.865, bottom=0.30)
    meta = pd.read_csv(DATA / 'metadata.csv', dtype={'protein_id': str})
    A = pd.read_csv(DERIVED / 'assay_summary.csv')
    A['polymer'] = A.polymer.str.lower()
    A = A.set_index('polymer').reindex(ORDER)
    NONB = '#C9CED6'                 # non-binding: light gray (binding is green, not a family color)
    BAD_DATA = '#EDE1F5'

    # a — binding labels by polymer
    ax = fig.add_subplot(gs[0, 0])
    yy = np.arange(len(ORDER))[::-1]
    nmax = int(len(meta))
    percentage_x = nmax + 68
    for i, p in enumerate(ORDER):
        r = A.loc[p]; y = yy[i]
        ax.barh(y, r.binding, color=GREEN, height=0.64)
        ax.barh(y, r.non_binding, left=r.binding, color=NONB, height=0.64)
        ax.barh(y, r.excluded_bad_data, left=r.eligible, color=BAD_DATA, height=0.64)
        ax.text(r.binding / 2, y, f'{int(r.binding)}', ha='center', va='center',
                fontsize=FS_NOTE, color='white', fontweight='bold')
        ax.text(r.binding + r.non_binding / 2, y, f'{int(r.non_binding)}', ha='center',
                va='center', fontsize=FS_NOTE, color=INK, fontweight='bold')
        ax.text(percentage_x, y, f'{100 * r.binding / r.eligible:.0f}%', va='center',
                ha='center', fontsize=FS_NOTE + 0.2, color=INK, fontweight='bold')
    ax.text(percentage_x, len(ORDER) - 0.38, '% binding', ha='center', va='bottom',
            fontsize=FS_NOTE, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels([LABEL[p] for p in ORDER], fontsize=FS_LABEL)
    ax.set_xlabel('# CBMs', fontsize=FS_LABEL)
    ax.set_xlim(0, nmax); ax.set_ylim(-0.6, len(ORDER) - 0.35)
    ax.set_xticks([0, 100, 200, 300, 400, 500, 600, 700])
    ax.tick_params(labelsize=FS_TICK, length=2)
    ax.legend(handles=[Patch(facecolor=GREEN, label='binding'),
                       Patch(facecolor=NONB, label='non-binding'),
                       Patch(facecolor=BAD_DATA, label='Excluded (bad data)')],
              frameon=False, fontsize=FS_NOTE, ncol=3, loc='upper left',
              bbox_to_anchor=(-0.01, -0.28), handlelength=1.5, handleheight=1.0,
              handletextpad=0.5, columnspacing=1.6, borderaxespad=0)
    panel_letter(ax, 'a', dx=38)

    # b — family representation
    ax = fig.add_subplot(gs[0, 1])
    fam = meta.cbm_family.value_counts().reindex(['CBM2', 'CBM3', 'CBM10', 'CBM64'])
    for i, (v, c) in enumerate(zip(fam.values, [BLUE, SKY, ORANGE, PURPLE])):
        ax.bar(i, v, color=c, width=0.68)
        ax.text(i, v + 14, f'{int(v)}', ha='center', fontsize=FS_NOTE + 0.4,
                fontweight='bold', color=INK)
        ax.text(i, v + 74, f'{100 * v / fam.sum():.0f}%', ha='center',
                fontsize=FS_NOTE, color='black')
    ax.set_xticks(range(len(fam))); ax.set_xticklabels(fam.index, fontsize=FS_TICK,
                                                       rotation=35, ha='right',
                                                       rotation_mode='anchor')
    ax.set_ylabel('CBMs', fontsize=FS_LABEL); ax.set_ylim(0, 690)
    ax.tick_params(labelsize=FS_TICK, length=2)
    ax.text(0.97, 0.80, f'{len(meta)} CBMs\n{meta.organism.nunique()} organisms\n'
                        f'{meta.sequence.str.len().min()}–'
                        f'{meta.sequence.str.len().max()} residues',
            transform=ax.transAxes, ha='right', va='top', fontsize=FS_NOTE, color='black',
            linespacing=1.3)
    panel_letter(ax, 'b', dx=38)

    save(fig, 'figure2_dataset',
         'Composition of the 720 curated CBMs: binding and non-binding labels and '
         'bad-data entries for each polymer, and representation of the four CBM families.')


# ══════════════════════════════════════════════════════ 3 — structure in the raw data


# ═══════════════════════════════════════════ S2 (supplementary) — a stickiness axis


def blend(colors):
    """Mean of several hex colors, mixed in linear-light rather than sRGB.

    A set built from several blocks should read as a mixture of their colors, not as
    whichever block happens to come last. Averaging raw sRGB values darkens and muddies
    the result because sRGB is gamma-encoded; converting to linear light, averaging
    there, and converting back keeps the mixture at the perceived brightness of its
    parts, which is what makes a two-block bar look like a genuine blend of two colors
    rather than a third unrelated one.
    """
    import matplotlib.colors as mc
    lin = np.array([[c ** 2.2 for c in mc.to_rgb(h)] for h in colors]).mean(axis=0)
    return mc.to_hex([v ** (1 / 2.2) for v in lin])


def feature_set_groups(names=None):
    """The four feature sets as (tag, description, feature-name list, color), in order."""
    from pythia.seqsearch import PHYS_NAMES
    from pythia.seqsearch import feature_names
    names = names if names is not None else feature_names()
    n = len(PHYS_NAMES)
    feature_sets = [('aac', 'amino-acid composition + log domain length', names[:21], SKY),
              ('phys', 'physicochemical features + aromatic spacing', names[21:21 + n], GREEN),
              ('class', 'reduced-alphabet class fractions', names[21 + n:27 + n], ORANGE),
              ('pair', 'adjacent class pairs — local sequence-order frequencies',
               names[27 + n:], VERM)]
    assert [len(b[2]) for b in feature_sets] == [21, n, 6, 36], \
        f'feature counts changed: {[len(b[2]) for b in feature_sets]}'
    return feature_sets


# The feature sets are laid out with the two that carry signal first -- composition, then
# adjacency -- rather than in feature-vector order.  feature_set_groups() must stay in
# vector order (figure S3 slices it positionally), so the reordering happens here.
DISPLAY_FEATURE_SETS = ('aac', 'pair', 'phys', 'class')
CANONICAL_FEATURE_SETS = ('aac', 'phys', 'class', 'pair')   # how the benchmark names a feature set






# ═════════════════════════════════════════════════════════════ 5 — feature sets
def figure_feature_sets():
    """The 2^4-1 factorial over the four sequence blocks.

    Panel a is an UpSet-style matrix rather than fifteen tick labels, which at this
    count are unreadable; the dot matrix lets a block's column be scanned to see what
    its presence is worth. Panel b is the statistic the factorial exists to compute --
    each block's marginal value, paired within (polymer, model) across all seven
    contexts of the other three blocks.
    """
    from itertools import combinations
    b = load_benchmark()
    individual = load_outer_evaluations()
    BL = list(DISPLAY_FEATURE_SETS)          # same order as figure 4a
    BCOL = {'aac': SKY, 'phys': GREEN, 'class': ORANGE, 'pair': VERM}
    BLAB = dict(FEATURE_SET_TAGS)             # AAC, Phys, Class, Pair (defined in the Methods and Figure 3)
    rng = np.random.default_rng(3)

    fig = plt.figure(figsize=(12.8, 7.8))
    outer = fig.add_gridspec(2, 2, width_ratios=[1.42, 1.0],
                             height_ratios=[1.0, 0.88], wspace=0.26, hspace=0.46)
    ga = outer[:, 0].subgridspec(1, 2, width_ratios=[0.46, 1.0], wspace=0.03)

    f = (b.groupby('features').agg(auc=('auc', 'mean'), nf=('n_features', 'max'))
         .sort_values('auc'))
    order = list(f.index)
    top = len(order) - 0.35          # headroom inside the axes for column labels

    # a ── the bars
    ax = fig.add_subplot(ga[0, 1])
    for i, name in enumerate(order):
        points = individual.loc[individual.features == name, 'auc'].to_numpy()
        ax.scatter(points, i+rng.uniform(-.22,.22,len(points)), s=.5, color=MID, alpha=.09, edgecolors='none', rasterized=True, zorder=2)
        v = b[b.features == name].auc.values
        draws = rng.choice(v, size=(4000, len(v)), replace=True).mean(axis=1)
        lo, hi = np.percentile(draws, 2.5), np.percentile(draws, 97.5)
        # Neutral bars leave feature-block identity to the presence matrix.
        ax.barh(i, f.auc[name] - 0.5, left=0.5, height=0.62,
                color=LIGHT, alpha=0.85, zorder=1)
        ax.plot([lo, hi], [i, i], color=MID, lw=2.4,
                solid_capstyle='round', zorder=3)
        ax.text(.802, i, f'{f.auc[name]:.3f}', va='center', ha='right', fontsize=6.3,
                color=INK, fontweight='bold')
    ax.axvline(0.5, color=INK, lw=1.1)
    ax.set_ylim(-1.60, top + 0.35); ax.set_yticks([])
    ax.set_xlim(.26,.82)
    ax.set_xlabel('Mean AUC over 24 models × 6 polymers', fontsize=FS_LABEL)
    ax.tick_params(labelsize=6.4, length=2)
    ax.spines['left'].set_visible(False)
    ax.text(0.5008, -1.48, 'AUC = 0.5', fontsize=FS_NOTE, color=INK)

    # a ── the block-presence matrix, sharing the row positions
    mat = fig.add_subplot(ga[0, 0], sharey=ax)
    mat.set_xlim(-0.7, len(BL) + 0.95); mat.axis('off')
    for i, name in enumerate(order):
        has = set(name.split('+'))
        on = [j for j, blk in enumerate(BL) if blk in has]
        if len(on) > 1:
            mat.plot([min(on), max(on)], [i, i], color=LIGHT, lw=1.5, zorder=1)
        for j, blk in enumerate(BL):
            mat.scatter(j, i, s=58, color=BCOL[blk] if blk in has else '#FFFFFF',
                        edgecolor=BCOL[blk] if blk in has else LIGHT, lw=0.9, zorder=2)
        mat.text(len(BL) + 0.85, i, f'{int(f.nf[name])}', fontsize=6.1, color=MID,
                 va='center', ha='right')
    # short codes as column heads: the full names are spelled out in panel b and fig. 4
    for j, blk in enumerate(BL):
        mat.text(j, -0.95, FEATURE_SET_TAGS[blk], fontsize=FS_NOTE, color=BCOL[blk], ha='center',
                 va='center', fontweight='bold')
    mat.text(len(BL) + 0.85, -0.95, 'n', fontsize=6.2, color=MID, ha='right',
             va='center', style='italic')
    hdr(ax, 'a', 'All 15 combinations of the four blocks',
        y=1.045, x0=-0.545)

    # b ── the marginal value of each block, paired across contexts
    ax = fig.add_subplot(outer[0, 1])
    piv = {(r.polymer, r.model, frozenset(r.features.split('+'))): r.auc
           for r in b.itertuples()}
    keys = sorted({(p, m) for p, m, _ in piv})
    stats_ = {}
    for blk in BL:
        others = [x for x in BL if x != blk]
        per = {k: [] for k in keys}
        for r in range(1, 4):
            for ctx in combinations(others, r):
                s_ = frozenset(ctx)
                for k in keys:
                    a0, a1 = piv.get((*k, s_)), piv.get((*k, s_ | {blk}))
                    if a0 is not None and a1 is not None:
                        per[k].append(a1 - a0)
        flat = [d for k in keys for d in per[k]]
        if not flat:
            continue
        idx = [k for k in keys if per[k]]          # resample whole (polymer, model)
        draws = []                                 # units so the pairing survives
        for _ in range(4000):
            pick = rng.choice(len(idx), size=len(idx), replace=True)
            draws.append(np.mean([d for j in pick for d in per[idx[j]]]))
        stats_[blk] = (float(np.mean(flat)), float(np.percentile(draws, 2.5)),
                       float(np.percentile(draws, 97.5)), len(flat))
    shown = [x for x in BL if x in stats_]
    for i, blk in enumerate(shown):
        m, lo, hi, n = stats_[blk]
        ax.bar(i, m, 0.58, color=BCOL[blk], alpha=0.40)
        ax.plot([i, i], [lo, hi], color=BCOL[blk], lw=2.6, solid_capstyle='round',
                zorder=3)
        star = '  ★' if (hi < 0 or lo > 0) else ''
        if m > 0:
            ax.annotate(minus(f'{m:+.3f}{star}'), (i, hi), textcoords='offset points',
                        xytext=(0, 5), ha='center', va='bottom', fontsize=FS_LABEL,
                        color=INK, fontweight='bold')
        else:
            ax.annotate(minus(f'{m:+.3f}{star}'), (i, lo), textcoords='offset points',
                        xytext=(0, -6), ha='center', va='top', fontsize=FS_LABEL,
                        color=INK, fontweight='bold')
    ax.axhline(0, color=INK, lw=1.1)
    ax.set_xticks(np.arange(len(shown)))
    ax.set_xticklabels([BLAB[x] for x in shown], fontsize=6.8, linespacing=1.35)
    ax.set_xlim(-0.65, len(shown) - 0.35)
    ax.set_ylabel('Mean ΔAUC from adding the block', fontsize=FS_LABEL)
    ax.tick_params(labelsize=6.6, length=2)
    ax.margins(y=0.26)
    best = max(stats_, key=lambda k: stats_[k][0])
    hdr(ax, 'b', 'Marginal value of each block', y=1.10)

    # c ── the same marginal, split by polymer
    ax = fig.add_subplot(outer[1, 1])
    M = np.full((len(ORDER), len(BL)), np.nan)
    for r_, pol in enumerate(ORDER):
        for c_, blk in enumerate(BL):
            others = [x for x in BL if x != blk]
            d = []
            for n in range(1, 4):
                for ctx in combinations(others, n):
                    s_ = frozenset(ctx)
                    for k in keys:
                        if k[0] != pol:
                            continue
                        a0, a1 = piv.get((*k, s_)), piv.get((*k, s_ | {blk}))
                        if a0 is not None and a1 is not None:
                            d.append(a1 - a0)
            if d:
                M[r_, c_] = float(np.mean(d))
    lim = np.nanmax(np.abs(M))
    ax.imshow(M, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    for r_ in range(len(ORDER)):
        for c_ in range(len(BL)):
            v = M[r_, c_]
            ax.text(c_, r_, minus(f'{v:+.3f}'), ha='center', va='center', fontsize=FS_NOTE,
                    color='white' if abs(v) > lim * 0.62 else INK,
                    fontweight='bold' if abs(v) > 0.010 else 'normal')
    ax.set_xticks(range(len(BL)))
    ax.set_xticklabels([BLAB[x] for x in BL], fontsize=6.4, linespacing=1.3)
    for t, blk in zip(ax.get_xticklabels(), BL):
        t.set_color(BCOL[blk])
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([LABEL[q] for q in ORDER], fontsize=7.0)
    ax.tick_params(length=1.5)
    hdr(ax, 'c', 'The same marginal, by polymer (descriptive)',
        y=1.20)

    save(fig, 'figure5_feature_sets',
         'Full factorial over the four sequence blocks, the marginal value of each, and '
         'how that value differs between polymers.')


# ════════════════════════════════════════════════════════════ 6 — model families
def figure_model_families():
    b = load_benchmark()
    individual = load_outer_evaluations()
    fig = plt.figure(figsize=(11.2, 6.8))
    gs = fig.add_gridspec(1, 2, wspace=0.42)
    rng = np.random.default_rng(17)
    famcol = MODEL_FAMILY_COLORS

    def ci(vals, n=4000):
        s = rng.choice(vals, size=(n, len(vals)), replace=True).mean(axis=1)
        return np.percentile(s, 2.5), np.percentile(s, 97.5)

    # a — AUC
    ax = fig.add_subplot(gs[0, 0])
    m = b.groupby(['model', 'family']).auc.mean().reset_index().sort_values('auc')
    for i, r in enumerate(m.itertuples()):
        points = individual.loc[individual.model == r.model,'auc'].to_numpy()
        ax.scatter(points, i+rng.uniform(-.22,.22,len(points)), s=.6, color=famcol.get(r.family,MID), alpha=.10, edgecolors='none', rasterized=True, zorder=2)
        v = b[b.model == r.model].auc.values
        lo, hi = ci(v)
        col = famcol.get(r.family, MID)
        ax.barh(i, r.auc - 0.5, left=0.5, height=0.66, color=col, alpha=0.42)
        ax.text(.802, i, f'{r.auc:.3f}', va='center', ha='right', fontsize=FS_NOTE, color=INK, fontweight='bold')
        ax.plot([lo, hi], [i, i], color=col, lw=2.0, alpha=1.0,
                solid_capstyle='round', zorder=3)
    ax.axvline(0.5, color=INK, lw=1.1)
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels([MODEL_LABEL[s] for s in m.model.to_list()], fontsize=FS_TICK)
    ax.set_xlim(.26,.82)
    ax.set_xlabel('Mean AUC over 15 feature sets × 6 polymers', fontsize=FS_LABEL)
    ax.tick_params(labelsize=6.6, length=2)
    ax.text(0.5015, -0.85, 'random ranking (AUC = 0.5)', fontsize=FS_NOTE, color=INK)
    ax.legend(handles=[Line2D([], [], color=c, lw=5, label=FAMILY_LABEL[k])
                       for k, c in famcol.items()],
              frameon=False, fontsize=FS_NOTE, loc='lower right', ncol=1, handlelength=1.2)
    hdr(ax, 'a', 'Ranking quality of the 24 classifier architectures', y=1.075)

    # b — AP lift over prevalence, in the same model order
    ax = fig.add_subplot(gs[0, 1])
    b = b.assign(ap_lift=b.ap - b.prevalence)
    a = b.groupby('model').ap_lift.mean().reindex(m.model.values)
    for i, name in enumerate(m.model.values):
        v = b[b.model == name].ap_lift.values
        lo, hi = ci(v)
        col = famcol.get(m.family.iloc[i], MID)
        ax.barh(i, a[name], height=0.66, color=col, alpha=0.42)
        ax.plot([lo, hi], [i, i], color=col, lw=2.0, alpha=1.0,
                solid_capstyle='round', zorder=3)
        ax.text(hi + 0.0012, i, f'{a[name]:.3f}', va='center', fontsize=FS_NOTE, color=MID)
    ax.axvline(0, color=INK, lw=1.1)
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels([MODEL_LABEL[s] for s in m.model.to_list()], fontsize=FS_TICK)
    ax.set_xlim(0, 0.092)
    ax.set_xlabel('Mean AP − prevalence', fontsize=FS_LABEL)
    ax.tick_params(labelsize=6.6, length=2)
    ax.text(0.0015, -0.85, 'Prevalence reference', fontsize=FS_NOTE, color=INK)
    rho = m.set_index('model').auc.corr(a, method='spearman')
    hdr(ax, 'b', 'Average precision above prevalence, same order as a', y=1.075)
    save(fig, 'figure6_model_families',
         'All 24 model specifications under both ranking metrics, with descriptive intervals.')


# ═════════════════════════════════════════════════════════════ 7 — significance
def figure_significance():
    """All fixed setups, with an exploratory cluster-bootstrap screen."""
    b = load_benchmark_cells()
    fig = plt.figure(figsize=(11.2, 4.2))

    # b — the complete all-data benchmark, with its exploratory screening layer
    ax = fig.add_subplot(111)
    # Nothing in this panel is a release.  The shipped models come from the separate
    # 100-split campaign, which uses a different fold design and reports test
    # AUC; the cell here that shares their estimator and feature-set name is a
    # different quantity and must not be dressed up as the artifact.
    for i, p in enumerate(ORDER):
        g = b[b.polymer == p]
        hit = g[g.screening_holm_0_05.astype(bool)]
        other = g[~g.screening_holm_0_05.astype(bool)]
        ax.scatter(np.random.default_rng(2400 + i).normal(i, 0.115, len(other)),
                   other.auc, s=11, color=LIGHT, alpha=0.9,
                   edgecolor='none', zorder=1)
        ax.scatter(np.random.default_rng(3400 + i).normal(i, 0.115, len(hit)),
                   hit.auc, s=12, color=[MODEL_FAMILY_COLORS[q] for q in hit.family], alpha=0.85,
                   edgecolor='none', zorder=2)
        n_screen = int(g.screening_holm_0_05.astype(bool).sum())
        ax.text(i, 0.4075, f'{n_screen}/{len(g)}', ha='center', fontsize=FS_LABEL,
                color=INK if n_screen else MID,
                fontweight='bold' if n_screen else 'normal')
    ax.axhline(0.5, color=INK, lw=1.2)
    ax.annotate('AUC = 0.5', xy=(1, 0.5), xycoords=('axes fraction', 'data'), xytext=(3, 0),
                textcoords='offset points', va='center', ha='left', fontsize=FS_NOTE, color=INK,
                annotation_clip=False)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL[p] for p in ORDER], fontsize=FS_LABEL)
    ax.set_xlim(-0.55, 5.55); ax.set_ylim(0.395, 0.675)
    ax.set_ylabel('AUC', fontsize=FS_LABEL); ax.tick_params(labelsize=FS_TICK, length=2)
    ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ax.annotate('Holm passes:', xy=(0, 0.4075), xycoords=('axes fraction', 'data'), xytext=(-4, 0),
                textcoords='offset points', va='center', ha='right', fontsize=FS_NOTE, color=MID,
                annotation_clip=False)
    passing_families = set(b.loc[b.screening_holm_0_05.astype(bool), 'family'])
    handles = [Line2D([], [], marker='o', ls='', ms=4, color=LIGHT,
                      label='Non-significant')]
    handles += [Line2D([], [], marker='o', ls='', ms=4, color=color,
                       label=FAMILY_LABEL[family])
                for family, color in MODEL_FAMILY_COLORS.items() if family in passing_families]
    ax.legend(handles=handles, title='Holm passes by model family',
              frameon=False, fontsize=6.4, title_fontsize=6.4, loc='upper right', ncol=4,
              columnspacing=1.2)
    n_screen = int(b.screening_holm_0_05.astype(bool).sum())
    hdr(ax, '', 'Exploratory performance landscape across model–feature configurations', y=1.16)
    save(fig, 'figure7_significance',
         f'The {len(b):,}-cell exploratory model–feature search map; '
         'mean of 20 individual outer AUCs per setup, not selected-release performance.')




# ═══════════════════════════════ S3 — the dataset in feature space
def figure_homology_cluster_sizes():
    """Show usable label coverage and homology-cluster size by CBM family."""
    from pythia.data import POLYMERS, binary_label, load_metadata

    meta = load_metadata(DATA / 'metadata.csv')
    assay = meta[[f'binding_{polymer}' for polymer in POLYMERS]]
    usable = assay.apply(lambda column: column.map(binary_label).notna()).sum(axis=1)
    counts = usable.value_counts().sort_index()
    fig, (coverage, ax) = plt.subplots(2, 1, figsize=(PUB_W, 4.55))
    fig.subplots_adjust(left=.145, right=.83, bottom=.11, top=.94, hspace=.65)
    fig.text(.017, .949, 'a', va='bottom', fontweight='bold', fontsize=FS_PANEL)
    fig.text(.017, ax.get_position().y1+.015, 'b', va='bottom',
             fontweight='bold', fontsize=FS_PANEL)
    coverage.barh(counts.index, counts, height=.57,
                  color=[BLUE if n == len(POLYMERS) else LIGHT for n in counts.index])
    for n, count in counts.items():
        coverage.annotate(f'{count}  ({count/len(meta):.1%})', (count, n),
                          xytext=(5, 0), textcoords='offset points', va='center',
                          color=INK, fontsize=FS_LABEL, fontweight='bold')
    coverage.set_yticks(counts.index)
    coverage.invert_yaxis()
    coverage.set_xlim(0, 1.22 * counts.max())
    coverage.set_xlabel('CBMs')
    coverage.set_ylabel('Polymers with usable labels')
    coverage.tick_params(axis='y', length=0)

    meta = meta[['protein_id', 'cbm_family']]
    groups = pd.read_csv(DERIVED / 'sequence_groups.csv')
    members = meta.merge(groups, on='protein_id', validate='one_to_one')
    sizes = members.groupby('group_id').protein_id.transform('size')
    size_labels = ['1', '2', '3–4', '5–6', '7–9', '10–19', '20–29', '30–39']
    size_edges = [0, 1, 2, 4, 6, 9, 19, 29, 39]
    while sizes.max() > size_edges[-1]:
        size_labels.append(f'{size_edges[-1] + 1}–{size_edges[-1] + 10}')
        size_edges.append(size_edges[-1] + 10)
    members['cluster_size'] = pd.cut(sizes, size_edges, labels=size_labels)
    families = ['CBM2', 'CBM3', 'CBM10', 'CBM64']
    cluster_counts = members.groupby('cbm_family').group_id.nunique().reindex(families)
    size_counts = (pd.crosstab(members.cbm_family, members.cluster_size)
                   .reindex(index=families, columns=size_labels, fill_value=0))
    shares = size_counts.div(size_counts.sum(axis=1), axis=0) * 100

    rows = np.arange(len(families))
    start = np.zeros(len(rows))
    shades = [LIGHT, *mpl.colormaps['Blues'](np.linspace(.22, .93, len(size_labels) - 1))]
    for label, color in zip(size_labels, shades):
        width = shares[label].to_numpy()
        ax.barh(rows, width, left=start, color=color, height=.60,
                edgecolor='white', linewidth=.6, label=label)
        red, green, blue = mcolors.to_rgb(color)
        text_color = 'white' if .2126 * red + .7152 * green + .0722 * blue < .5 else INK
        for row, left, share, count in zip(rows, start, width, size_counts[label]):
            if count:
                ax.text(left + share / 2, row, str(count), ha='center', va='center',
                        fontsize=FS_TICK, fontweight='bold', color=text_color)
        start += width
    for row, count in zip(rows, cluster_counts):
        ax.text(1.16, row, str(count), transform=ax.get_yaxis_transform(),
                ha='center', va='center', fontweight='bold', color=INK)
    ax.text(1.16, 1.01, 'Homology clusters', transform=ax.transAxes,
            ha='center', va='bottom', color=INK, fontsize=FS_LABEL)
    ax.set_yticks(rows, families)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('Share of CBMs within each family')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.legend(title='CBMs per homology cluster', loc='lower left', ncol=len(size_labels),
              bbox_to_anchor=(-.012, 1.045), frameon=False, handlelength=1, columnspacing=.7, handletextpad=.4)
    save(fig, 'figureS1_homology_cluster_sizes',
         'Usable binding labels per CBM and homology-cluster sizes by family.')

def figure_feature_distributions():
    """Show the nonzero density, median and exact-zero frequency of each feature."""
    from scipy.stats import gaussian_kde
    from pythia.seqsearch import build_feature_sets, FEATURE_SET_KEYS, FEATURE_NAMES_BY_SET

    ids = pd.read_csv(DATA / 'metadata.csv', dtype={'protein_id': str}).protein_id
    feature_values = build_feature_sets(ids.to_list())
    values = np.hstack([feature_values[key] for key in FEATURE_SET_KEYS])
    names = [name for key in FEATURE_SET_KEYS for name in FEATURE_NAMES_BY_SET[key]]
    groups = feature_set_groups(names)
    column_by_name = dict(zip(names, values.T))

    fig = plt.figure(figsize=(PUB_W, 8.7))
    layout = fig.add_gridspec(1, 2, wspace=0.16, left=0, right=1, top=.97, bottom=.02)
    def format_value(value, name):
        if FEATURE_LABELS[name].endswith('%'):
            return f'{value:.2%}'
        if abs(value) >= 100:
            return f'{value:,.0f}'
        return minus(f'{value:.3g}')

    for col, feature_groups in enumerate((groups[:3], groups[3:])):
        ax = fig.add_subplot(layout[0, col])
        ax.axis('off')
        ax.set_xlim(-.68, 2.00)
        # Shared row height keeps the smaller Pair column aligned with the others.
        ax.set_ylim(-43, 2.4)
        for position, title in [(-.055, 'Min'), (1.055, 'Max'), (1.66, 'Median'), (1.97, 'Zeros')]:
            ax.text(position, 1.63, title, ha='left' if title == 'Max' else 'right',
                    fontsize=FS_NOTE, fontweight='bold')
        row = 0
        for tag, _, features, color in feature_groups:
            ax.text(-.67, -row+.76, FEATURE_SET_TAGS[tag], fontsize=FS_LABEL,
                    color=color, fontweight='bold', va='center')
            ax.plot([-.67, 1.97], [-row+.47, -row+.47], color=color, lw=.7, alpha=.5)
            for name in features:
                sample = column_by_name[name].astype(float)
                minimum = sample.min()
                span = np.ptp(sample)
                scaled = (sample - minimum) / span if span > 0 else np.full(sample.shape, .5)
                nonzero = scaled[sample != 0]
                baseline = -row-.21
                ax.plot([0, 1], [baseline, baseline], lw=.35, color=LIGHT)
                if nonzero.size and np.ptp(nonzero) > 0:
                    grid = np.linspace(nonzero.min(), nonzero.max(), 128)
                    density = gaussian_kde(nonzero)(grid)
                    ax.fill_between(grid, baseline, baseline + .62*density/density.max(),
                                    color=color, alpha=.57, linewidth=0)
                elif nonzero.size:
                    ax.vlines(nonzero[0], baseline, baseline+.62, color=color, lw=1.1)

                ax.vlines([0, 1], baseline-.06, baseline+.06, color=MID, lw=.45)
                ax.vlines(np.median(scaled), baseline-.13, baseline+.14, color=INK, lw=.7)
                ax.text(-.40, -row, FEATURE_LABELS[name], fontsize=6.1,
                        color=INK, ha='right', va='center')
                ax.text(-.055, -row, format_value(minimum, name), fontsize=6.0,
                        color=MID, ha='right', va='center')
                ax.text(1.055, -row, format_value(sample.max(), name), fontsize=6.0,
                        color=MID, ha='left', va='center')
                ax.text(1.66, -row, format_value(np.median(sample), name), fontsize=6.0,
                        ha='right', va='center')
                ax.text(1.97, -row, f'{np.mean(sample == 0):.1%}', fontsize=6.0,
                        color=MID, ha='right', va='center')
                row += 1
            row += .65
    save(fig, 'figureS2_feature_distributions',
         'One-sided violins, medians and exact-zero frequencies for the 78 sequence features.')


def figure_campaign():
    """Descriptive fold assignment sensitivity and release selection; original panels a and c."""
    runs = pd.read_csv(ROOT / 'figure-build/campaign/runs.csv')
    reg = json.loads((ROOT / 'models' / 'registry_trained_models.json').read_text())
    shipped = {p: reg['models'][p]['run_id'] for p in ORDER}
    # A partial campaign would place the mean incorrectly.
    missing = sorted({r for r in shipped.values()} - set(runs.run_id))
    if missing:
        raise RuntimeError(
            f'The campaign covers {runs.run_id.nunique()} seeds and is missing '
            f'the shipped run(s) {", ".join(missing)}. Rebuild the full campaign table '
            'in notebook 05 before drawing the release campaign panel.')
    rng = np.random.default_rng(11)

    fig = plt.figure(figsize=(11.2, 7.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.86], hspace=0.70)

    # a — the whole campaign, and where the shipped run sits in it
    ax = fig.add_subplot(gs[0])
    yy = np.arange(len(ORDER))[::-1]
    for i, p in enumerate(ORDER):
        s = runs[runs.polymer == p]; y = yy[i]
        ax.scatter(s.auc, y + rng.uniform(-0.17, 0.17, len(s)), s=9, color=SKY,
                   alpha=0.45, edgecolor='none', zorder=1)
        lo, hi = np.percentile(s.auc, [5, 95])
        ax.plot([lo, hi], [y, y], color=MID, lw=2.4, solid_capstyle='round', zorder=2)
        ax.scatter(s.auc.mean(), y, s=44, color=INK, zorder=3,
                   edgecolor='white', linewidth=0.8)
        w = s[s.run_id == shipped[p]].iloc[0]
        ax.scatter(w.auc, y, s=64, marker='D', color=SITE_PURPLE, zorder=4,
                   edgecolor='white', linewidth=0.9)
        ax.text(w.auc, y + 0.31, f'{w.auc:.3f}', ha='center', fontsize=FS_NOTE,
                color=SITE_PURPLE, fontweight='bold')
        ax.text(0.775, y, f'mean {s.auc.mean():.3f}   STD {s.auc.std():.3f}',
                fontsize=FS_NOTE, va='center', color=MID)
        ax.text(0.905, y, f'released model: +{w.auc - s.auc.mean():.3f} above mean',
                fontsize=FS_NOTE, va='center', color=SITE_PURPLE)
    ax.axvline(0.5, color=INK, lw=1.3)
    ax.text(0.5025, -0.66, 'AUC = 0.5', fontsize=FS_NOTE, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels([LABEL[p] for p in ORDER], fontsize=FS_LABEL)
    ax.set_xlim(0.38, 1.06); ax.set_xticks(np.arange(0.40, 0.80, 0.05))
    ax.set_ylim(-0.95, 5.75)
    ax.set_xlabel('Test AUC', fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK, length=2)
    ax.spines['left'].set_bounds(-0.5, 5.5)
    ax.legend(handles=[
        Line2D([], [], ls='none', marker='o', ms=3.4, color=SKY, label='seed'),
        Line2D([], [], color=MID, lw=2.4, label='5th–95th percentile'),
        Line2D([], [], ls='none', marker='o', ms=5.2, color=INK, label='mean'),
        Line2D([], [], ls='none', marker='D', ms=5.4, color=SITE_PURPLE, label='released model')],
        loc='lower right', bbox_to_anchor=(1.0, -0.30), ncol=4, frameon=False,
        fontsize=FS_NOTE, handletextpad=0.4, columnspacing=1.5)
    hdr(ax, 'a', 'Released models relative to the 100-seed campaign', y=1.20)

    # c — observed association, not proof that a release criterion is optimal
    ax = fig.add_subplot(gs[1])
    rs = [np.corrcoef(runs[runs.polymer == p].validation_auc,
                      runs[runs.polymer == p].auc)[0, 1] for p in ORDER]
    ax.barh(yy, rs, height=0.52, color=VERM, alpha=0.85, edgecolor='none')
    for y, r in zip(yy, rs):
        ax.text(r - 0.018, y, minus(f'{r:+.2f}'), ha='right', va='center',
                fontsize=FS_LABEL, color=INK, fontweight='bold')
    ax.axvline(0, color=INK, lw=1.3)
    ax.set_yticks(yy); ax.set_yticklabels([LABEL[p] for p in ORDER], fontsize=FS_LABEL)
    ax.set_xlim(-0.72, 0.12); ax.set_ylim(-0.95, 5.75)
    ax.set_xlabel('Pearson correlation between validation AUC and test AUC', fontsize=FS_LABEL)
    ax.set_xticks([-0.6, -0.4, -0.2, 0.0])
    ax.set_xticklabels([minus(f'{v:.1f}') for v in (-0.6, -0.4, -0.2, 0.0)])
    ax.tick_params(labelsize=FS_TICK, length=2)
    ax.spines['left'].set_bounds(-0.5, 5.5)
    hdr(ax, 'c', 'Validation–test AUC association across the 100 seeds', y=1.22)

    save(fig, 'figure10_campaign',
         'The 100-seed campaign: selected-release uplift and validation–test associations within one dataset.')




if __name__ == '__main__':
    figure_dataset()
    figure_homology_cluster_sizes()
    figure_feature_distributions()
