"""Clarify the shared polymer rows and feature comparison using saved results."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("PYTHIA_DATASET_SIGNAL_OUT", ROOT / "publication/figures"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib import font_manager
from pythia.seqsearch import FEATURE_LABELS

ORDER = ["avicel", "chitin", "ldpe", "pet", "ps", "starch"]
LABELS = ["Avicel", "Chitin", "LDPE", "PET", "PS", "Starch"]
FAMILIES = ["CBM2", "CBM3", "CBM10", "CBM64"]
INK, MUTED = "#171717", "#171717"
TEAL, COPPER = "#167D87", "#BA5A3A"
NEUTRAL, PAPER, RULE = "#B7C1BF", "#F3F4F6", "#DCE2DD"
SOURCES = [
    "figure-build/exploratory/family_binding_rates.csv",
    "figure-build/exploratory/single_feature_auc.csv",
    "figure-build/campaign/runs.csv",
    "figure-build/data/assay_summary.csv",
    "models/registry_trained_models.json",
]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    with (ROOT / path).open() as handle:
        return list(csv.DictReader(handle))

source_hashes = {p: digest(ROOT / p) for p in SOURCES}
family = {(r["polymer"], r["family"]): r for r in read(SOURCES[0])}
features, runs = read(SOURCES[1]), read(SOURCES[2])
assays = {r["polymer"].lower(): r for r in read(SOURCES[3])}
registry = json.loads((ROOT / SOURCES[4]).read_text())["models"]
assert len(family) == 24 and len(features) == 468 and len(runs) == 600
prevalence = {}
for pol in ORDER:
    current = [family[pol, f] for f in FAMILIES]
    total_n = sum(int(r["n"]) for r in current)
    total_binding = sum(int(r["binding"]) for r in current)
    assert total_n == int(assays[pol]["eligible"])
    assert total_binding == int(assays[pol]["binding"])
    prevalence[pol] = total_binding / total_n
    for f in FAMILIES:
        row = family[pol, f]
        assert np.isclose(float(row["rate"]), int(row["binding"]) / int(row["n"]))

expected_medians = [.0357, -.0292, .0136, .0173, .0243, .0066]
expected_wins = [80, 39, 68, 65, 78, 54]
best, deltas, release_indices = [], [], []
for i, pol in enumerate(ORDER):
    descriptors = [r for r in features if r["polymer"] == pol]
    current = [r for r in runs if r["polymer"] == pol]
    assert len(descriptors) == 78 and len(current) == 100
    best.append(max(descriptors, key=lambda r: float(r["auc_oof"])))
    x = np.array([float(r["model_minus_univariate_auc"]) for r in current])
    assert round(float(np.median(x)), 4) == expected_medians[i]
    assert int((x > 0).sum()) == expected_wins[i]
    assert np.allclose(x, [float(r["auc"]) - float(r["univariate_auc"]) for r in current],
                       atol=1e-12, rtol=0)
    selected = [j for j, r in enumerate(current) if r["run_id"] == registry[pol]["run_id"]]
    assert len(selected) == 1
    j = selected[0]
    assert int(current[j]["split_seed"]) == registry[pol]["split_seed"]
    assert np.isclose(float(current[j]["auc"]), registry[pol]["test_auc"], atol=1e-12, rtol=0)
    assert np.isclose(x[j], registry[pol]["model_minus_univariate_auc"], atol=1e-12, rtol=0)
    release_indices.append(j)
    deltas.append(x)

# Use an installed print font when present, with a portable fallback.
arial = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
arial_bold = arial.with_name("Arial Bold.ttf")
if arial.exists() and arial_bold.exists():
    for font in [arial, arial_bold]:
        font_manager.fontManager.addfont(str(font))
    font_name = "Arial"
else:
    font_name = "DejaVu Sans"
mpl.rcParams.update({
    "font.family": font_name, "font.size": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6.8, "ytick.labelsize": 7,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK,
    "axes.unicode_minus": True, "axes.edgecolor": MUTED,
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": .6, "ytick.major.width": .6,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.hashsalt": "pythia-figure4-dataset-signals", "savefig.dpi": 600,
})

W, H = 7.0, 3.15
fig = plt.figure(figsize=(W, H), facecolor="white")
bottom, top = .69, 2.74

def axes(left, width):
    return fig.add_axes([left / W, bottom / H, width / W, (top - bottom) / H])

a, b, c = axes(.49, 1.67), axes(2.56, 1.72), axes(4.50, 1.88)
# Continuous bands link the same categorical polymer row across all panels,
# including the intervening gaps and the forest-win percentages.
row_height = (top - bottom) / 6
for row in [0, 2, 4]:
    fig.add_artist(Rectangle((.02 / W, (top - (row + 1) * row_height) / H),
                             (W - .04) / W, row_height / H,
                             transform=fig.transFigure, facecolor=PAPER,
                             linewidth=0, zorder=-10))
for ax in [a, b, c]:
    ax.set_facecolor("none")
    ax.set_ylim(5.5, -.5)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)

# a: retain the approved heatmap, including its observed percentages and exact
# polymer-specific sample sizes. Only the palette and typography change.
cmap = LinearSegmentedColormap.from_list("family_binding", ["#F1EEE4", "#B5D3CC", TEAL, "#11494E"])
norm = Normalize(0, 100)
a.set_xlim(-.5, 3.5)
for i, pol in enumerate(ORDER):
    for j, family_name in enumerate(FAMILIES):
        row = family[pol, family_name]
        n, value = int(row["n"]), 100 * float(row["rate"])
        face = cmap(norm(value))
        a.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=face,
                              edgecolor="white", linewidth=1.3, zorder=2))
        rgb = np.asarray(face[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        luminance = float(linear @ np.array([.2126, .7152, .0722]))
        ink_rgb = np.array(mpl.colors.to_rgb(INK))
        ink_linear = np.where(ink_rgb <= .04045, ink_rgb / 12.92, ((ink_rgb + .055) / 1.055) ** 2.4)
        ink_luminance = float(ink_linear @ np.array([.2126, .7152, .0722]))
        color = "white" if 1.05 / (luminance + .05) > (luminance + .05) / (ink_luminance + .05) else INK
        a.text(j, i - .13, f"{value:.0f}%", fontsize=7.5, fontweight="bold",
               ha="center", va="center", color=color, zorder=3)
        a.text(j, i + .20, f"n={n}", fontsize=6.8,
               ha="center", va="center", color=color, alpha=.80, zorder=3)
a.set_yticks(range(6), LABELS)
a.set_xticks(range(4), FAMILIES)
a.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False,
              length=0, pad=5, labelsize=6.8)
a.spines["bottom"].set_visible(False)
cbax = fig.add_axes([.70 / W, .32 / H, 1.25 / W, .075 / H])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbax,
                  orientation="horizontal", ticks=[0, 50, 100])
cb.outline.set_visible(False)
cb.ax.tick_params(length=2, pad=2, labelsize=6.8)
fig.text(1.325 / W, .49 / H, "Binding (%)",
         ha="center", fontsize=6.8, color=MUTED)

# b: preserve all feature scores. Highlighting is explicitly post hoc.
rng = np.random.default_rng(20261030)
b.set_xlim(.40, .68)
for i, pol in enumerate(ORDER):
    subset = [r for r in features if r["polymer"] == pol]
    x = np.array([float(r["auc_oof"]) for r in subset])
    y = i + .14 + rng.uniform(-.085, .085, len(x))
    # The chance reference stops short of the feature name on each row.
    b.plot([.5, .5], [i - .015, i + .46], color=MUTED, lw=.6, zorder=0)
    b.scatter(x, y, s=7.5, color=NEUTRAL, alpha=.65, edgecolors="none", zorder=2)
    value = float(best[i]["auc_oof"])
    b.scatter(value, i + .14, s=24, color=TEAL,
              edgecolors="white", linewidths=.6, zorder=4)
    b.text(.406, i - .23, FEATURE_LABELS[best[i]["feature"]],
           color=TEAL, fontsize=6.8, ha="left", va="center")
    b.text(value + .012, i + .14, f"{value:.3f}", color=TEAL,
           fontsize=6.8, fontweight="bold", ha="left", va="center")
b.set_yticks([])
b.set_xticks([.4, .5, .6])
b.tick_params(axis="x", length=3, pad=4)
b.set_xlabel("Test AUC (feature)", labelpad=7, fontsize=6.8)

# c: show the sign of every saved paired test difference, as well as its
# magnitude. The black square remains the median, not an uncertainty bound.
c.set_xlim(-.23, .23)
c.axvline(0, color=MUTED, lw=.65, zorder=0)
for i, x in enumerate(deltas):
    y = i + rng.uniform(-.17, .17, len(x))
    colors = [TEAL if value > 0 else COPPER if value < 0 else MUTED for value in x]
    c.scatter(x, y, s=8, c=colors, alpha=.52, edgecolors="none", zorder=2)
    c.scatter(float(np.median(x)), i, marker="s", s=16, color=INK,
              alpha=.90, edgecolors="none", zorder=4)
    j = release_indices[i]
    c.scatter(x[j], y[j], s=10, marker="D", facecolors="#5D69B1",
              alpha=.90, edgecolors="white", linewidths=.4, zorder=6)
    c.text(1.17, i, f"{expected_wins[i]}%", transform=c.get_yaxis_transform(),
           ha="center", va="center", fontsize=7.6, fontweight="bold",
           color=TEAL if expected_wins[i] > 50 else COPPER, clip_on=False)
c.text(1.17, 1.035, "Forest wins", transform=c.transAxes, ha="center",
       va="bottom", fontsize=6.8, color=MUTED)
c.set_yticks([])
c.set_xticks([-.2, -.1, 0, .1, .2], ["−0.2", "−0.1", "0", "+0.1", "+0.2"])
c.tick_params(axis="x", length=3, pad=4)
c.set_xlabel("Test ΔAUC (forest − feature)", labelpad=7, fontsize=6.8)
# Directly label the two sides of the contrast instead of a separate legend.
fig.text(4.55 / W, .12 / H, "Feature better", fontsize=6.8, color=COPPER)
fig.text(6.34 / W, .12 / H, "Forest better", fontsize=6.8, color=TEAL, ha="right")

for letter, title, left in [
    ("a", "CBM family", .05),
    ("b", "One feature at a time", 2.49),
    ("c", "Forest vs one feature", 4.43),
]:
    fig.text(left / W, 3.00 / H, letter, fontsize=10, fontweight="bold", va="center")

OUT.mkdir(exist_ok=True)
stem = OUT / "figure3_sequence_signals"
fig.savefig(stem.with_suffix(".png"), dpi=600)
fig.savefig(stem.with_suffix(".pdf"),
            metadata={"Creator": "Pythia", "CreationDate": None, "ModDate": None})
fig.savefig(stem.with_suffix(".svg"), metadata={"Creator": "Pythia", "Date": None})

caption = """Sequence signals and the incremental value of the forest. Polymer rows are shared across all panels. The target is the experimental binding/non-binding label for each polymer. (a) Observed family binding percentages and eligible sample sizes (n). Rates are descriptive and do not adjust for homology. (b) Pooled five-fold test AUCs for 78 sequence features, each used alone as a ranking score. Score direction was chosen on four training folds and applied to the test fold. Teal points and labels mark the highest test AUC across features for each polymer. (c) All 100 campaign forests per polymer are compared with a single feature on the same test CBMs. Forests use 57 AAC+Pair features. The feature and its direction were chosen from all 78 features using that seed's three training folds. Teal favors the forest and terracotta favors the feature. Black squares show median AUC differences. Purple diamonds identify the models selected for release. Right-hand percentages count seeds with higher forest test AUC. Release points are conditional on selection by test AUC. Repeated fold assignments share CBMs."""
stem.with_suffix(".caption.txt").write_text(caption + "\n")

assert all(digest(ROOT / p) == h for p, h in source_hashes.items())
assert all(t.get_fontsize() >= 6 for t in fig.findobj(mpl.text.Text) if t.get_text())
manifest = {
    "figure": "figure3_sequence_signals", "width_inches": W, "height_inches": H,
    "source_sha256": source_hashes, "all_sources_preserved": True,
    "font": font_name, "minimum_font_points": 6.8,
    "panel_a_cells": 24, "panel_b_descriptor_scores": 468,
    "panel_c_paired_test_differences": 600,
    "panel_a_color": "Observed binding percentage, common 0–100% scale",
    "panel_a_text": "Whole-number binding percentages and exact eligible sample sizes",
    "shared_polymer_rows": True,
    "continuous_row_bands": True,
    "repeated_polymer_labels_in_panel_c": False,
    "prediction_target": "Experimental binding/non-binding label for each polymer",
    "panel_c_forest_scope": "All 100 campaign forests per polymer, including the selected release",
    "descriptor_definitions_checked_against": ["pythia/seqsearch.py", "pythia/explore.py",
                                                "pythia/train_models.py"],
    "endpoint_prevalence": prevalence,
    "released_points": {p: {"seed": registry[p]["split_seed"], "delta_auc": registry[p]["model_minus_univariate_auc"], "source_index": release_indices[i]} for i, p in enumerate(ORDER)},
    "forest_win_counts": dict(zip(ORDER, expected_wins)),
    "median_differences": dict(zip(ORDER, [float(np.median(x)) for x in deltas])),
    "named_descriptor_highlights": [{k: r[k] for k in ["polymer", "feature", "auc_oof"]}
                                     for r in best],
    "new_fitting_or_statistical_tests": False,
    "figure_builder_modifies_documents": False,
}
stem.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"outputs": str(stem), "checks": "passed"}, indent=2))
