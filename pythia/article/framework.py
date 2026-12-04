"""Build the four-panel workflow figure from current dataset and campaign tables."""
from __future__ import annotations
from pathlib import Path
import json
import math
import os
import re
import shutil
import subprocess
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(os.environ.get("PYTHIA_FIG1_OUT", ROOT / "figure-build"))

# Author-approved tight horizontal arrangement: a, b, c, d in one row.
# Preserve panel geometry; no lower-row transforms or rerouting.
VB_W = 838
VB_H = 284

# Left margin
MARGIN_X = 14.0

# 4 Column widths: [a, b, c, d]
COL_W = [206.0, 246.0, 102.0, 196.0]

GAPS = [20.0, 20.0, 20.0]

# Compute column X positions
COLX = [0.0] * 4
COLX[0] = MARGIN_X
for i in range(1, 4):
    COLX[i] = COLX[i - 1] + COL_W[i - 1] + GAPS[i - 1]

# Core palette
BLACK = "#000000"
BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERM = "#D55E00"
PURPLE = "#CC79A7"
VIOLET = "#8B5CF6"
PINK = "#EC4899"

# Pythia Website Palette Tokens
SITE_ACCENT = "#5D69B1"
SITE_DEEP = "#454F91"
SITE_WASH = "#EEF0F8"
SITE_INK = "#1B1F30"
SITE_MID = "#6E7488"
SITE_FAINT = "#9AA0B4"
SITE_LINE = "#E2E5F0"
SITE_WARM = "#F6F5F1"

# Website Decision Badge Tokens (Green Binding Pill)
DECISION_BIND_BG = "#EDF6EF"
DECISION_BIND_BORDER = "#C5DFCB"
DECISION_BIND_TEXT = "#235B37"

MID = "#4B5563"
LIGHT_GRAY = "#D1D5DB"
BORDER_GRAY = "#E5E7EB"
BG_LIGHT = "#F8F9FA"
BG_WHITE = "#FFFFFF"

# Fold shades from the grouped-fold schematic
FOLD_SHADES = ["#F6F7F8", "#EFF1F2", "#E8EAED", "#E2E4E7", "#DBDEE2"]
FAM_COL = {"CBM2": BLUE, "CBM3": SKY, "CBM10": ORANGE, "CBM64": PURPLE}

# Typography
FONT = "'Helvetica', Arial, sans-serif"
SERIF_FONT = "Georgia, 'Source Serif 4', serif"
MONO_FONT = "'Menlo', 'Courier New', monospace"


def esc(s: str) -> str:
    s_str = str(s)
    if "&amp;" in s_str or "&lt;" in s_str or "&gt;" in s_str:
        return s_str
    return s_str.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rect(x, y, w, h, fill, stroke="none", sw=1, rx=0):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke != "none" else ""
    rx_str = f' rx="{rx}"' if rx > 0 else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{rx_str}{st}/>'


def line(x1, y1, x2, y2, stroke=BLACK, sw=1.2, marker="none", dash="none"):
    mk = f' marker-end="url(#{marker})"' if marker != "none" else ""
    da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{mk}{da}/>'


def text(x, y, s, size=11, fill=BLACK, anchor="start", weight="normal", font=FONT, style=""):
    st = f' font-style="{style}"' if style else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size:.1f}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{st}>{esc(s)}</text>')


def panel_header(idx: int, letter: str, title: str, subtitle: str):
    """Scientific figure panel header: bold letter a, b, c, d followed by title."""
    x = COLX[idx]
    return [
        text(x, 22, letter, 15.0, BLACK, "start", "bold"),
        text(x + 15, 21, title, 11.5, BLACK, "start", "bold"),
        text(x, 34, subtitle, 8.0, MID),
    ]


def make_arrow(idx: int):
    """Short, uniform connecting black arrow (~2 characters long) without text for minimal clean aesthetic."""
    x1 = COLX[idx] + COL_W[idx]
    x2 = COLX[idx + 1]
    cx = (x1 + x2) / 2.0
    y_arrow = 150.0

    # Short, uniform arrow: exactly 12.0 px long (centered in the 20 px inter-column gap)
    arrow_len = 12.0
    ax1 = cx - arrow_len / 2.0
    ax2 = cx + arrow_len / 2.0

    return [
        # Short uniform black connecting arrow (~2 chars long)
        f'<line x1="{ax1:.1f}" y1="{y_arrow:.1f}" x2="{ax2:.1f}" y2="{y_arrow:.1f}" '
        f'stroke="{BLACK}" stroke-width="1.6" marker-end="url(#tip-black)"/>',
    ]


# =========================================================================
# PANEL a: CBM binding dataset and homology-clustered fold assignment
# =========================================================================
def build_panel_a():
    """Panel a: Curated depletion assays + 5 cluster-disjoint folds stacked vertically."""
    x = COLX[0]
    cw = COL_W[0]
    out = ['<g id="panel-a-dataset-homology">']

    # Dataset and fold-assignment panel heading.
    out.append(text(x, 22, "a", 15.0, BLACK, "start", "bold"))

    top_y = 50.0

    # 1. Dataset Box Title
    out.append(text(x + 2, top_y + 9, "Characterized CBMs", 8.5, BLACK, "start", "bold"))

    # Dot X positions: 6 polymers with wide 14.5 px pitch
    dot_pitch = 14.5
    dot_x_base = x + cw - 6 - 5.5 * dot_pitch
    dot_xs = [dot_x_base + i * dot_pitch for i in range(6)]

    # Complete polymer names angled at -45° to prevent overlap
    headers = ["Avicel", "Chitin", "Starch", "PET", "LDPE", "PS"]
    hdr_y = top_y + 12.0
    for i, hdr in enumerate(headers):
        px = dot_xs[i] - 1.0
        out.append(f'<text x="{px:.1f}" y="{hdr_y:.1f}" font-family="{FONT}" font-size="7.4" fill="{MID}" '
                   f'text-anchor="start" font-weight="bold" transform="rotate(-45, {px:.1f}, {hdr_y:.1f})">{hdr}</text>')

    # 4 Authentic Verified Sequence Records from data/metadata.csv:
    # APR97 (CBM2): Chitin binder [0, 1, 0, 0, 0, 0]
    # APR910 (CBM3): Chitin & Starch binder [0, 1, 1, 0, 0, 0]
    # APR1136 (CBM10): Avicel, PET, LDPE, PS binder [1, 0, 0, 1, 1, 1]
    # APR1178 (CBM64): Avicel & LDPE binder [1, 0, 0, 0, 1, 0]
    seq_records = [
        # Sequence preview and metadata
        ("APR97",   "CBM2",  "SFNSDWGQGYCMNVTVTNPH", [0, 1, 0, 0, 0, 0]),
        ("APR910",  "CBM3",  "QESIYVEAKIKQSGANFLEI", [0, 1, 1, 0, 0, 0]),
        ("APR1136", "CBM10", "CNWYGTLTPLCNNTSNGWGY", [1, 0, 0, 1, 1, 1]),
        ("APR1178", "CBM64", "EEVTVPPLGCETYQPISLPY", [1, 0, 0, 0, 1, 0]),
    ]

    row_h = 15.0
    row_y0 = top_y + 19.0

    for idx, (acc, fam, seq, b_vec) in enumerate(seq_records):
        ry = row_y0 + idx * (row_h + 2.5)
        # Pill container
        out.append(rect(x + 2, ry, cw - 4, row_h, BG_WHITE, stroke=BORDER_GRAY, sw=0.8, rx=7.5))

        # Accession ID
        out.append(text(x + 5.5, ry + 10.5, acc, 7.6, BLACK, "start", "bold", font=MONO_FONT))

        # Family badge moved further left to x + 38.0
        f_col = FAM_COL[fam]
        out.append(rect(x + 38.0, ry + 2.0, 28.0, 11, f_col, rx=2))
        out.append(text(x + 52.0, ry + 10.0, fam, 7.2, "#FFFFFF", "middle", "bold"))

        # Expanded authentic CBM sequence preview
        out.append(text(x + 69.0, ry + 10.5, seq[:8] + "…", 7.2, BLACK, "start", font=MONO_FONT))

        # Binding Dots: green for binding, gray for non-binding
        for p_idx, is_bound in enumerate(b_vec):
            px = dot_xs[p_idx]
            py = ry + 7.5
            if is_bound:
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{GREEN}"/>')
            else:
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.0" fill="#CBD5E1"/>')

    # Source: Rennison et al. (2025) aligned to bottom-right of dataset (single line)
    cite_y = 150.0
    out.append(text(x + cw - 2.5, cite_y, "Rennison et al. (2025)", 7.0, MID, "end"))

    arrow_cx = x + 106.0
    ay1 = 140.0
    ay2 = 164.0
    out.append(f'<line x1="{arrow_cx:.1f}" y1="{ay1:.1f}" x2="{arrow_cx:.1f}" y2="{ay2:.1f}" '
               f'stroke="#94A3B8" stroke-width="1.6" marker-end="url(#tip-gray)"/>')

    # MMseqs2 keeps the defined clusters intact within folds.
    box_x = x + 2.0
    box_y = 142.5
    box_w = 98.0
    box_h = 24.0
    out.append(rect(box_x, box_y, box_w, box_h, DECISION_BIND_BG, stroke=DECISION_BIND_BORDER, sw=0.85, rx=3.5))
    chk_x = box_x + 7.5
    chk_cy = box_y + box_h / 2.0
    out.append(f'<path d="M {chk_x:.1f} {chk_cy - 0.5:.1f} L {chk_x + 2.8:.1f} {chk_cy + 2.4:.1f} L {chk_x + 7.8:.1f} {chk_cy - 3.4:.1f}" '
               f'fill="none" stroke="{DECISION_BIND_TEXT}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>')
    txt_x = chk_x + 12.0
    out.append(text(txt_x, box_y + 10.0, "MMseqs2 homology", 7.4, DECISION_BIND_TEXT, "start", "bold"))
    out.append(text(txt_x, box_y + 19.5, "clusters kept within folds", 6.4, DECISION_BIND_TEXT, "start"))

    card_w = 36.0
    card_gap = 4.0
    cards_w = 5 * card_w + 4 * card_gap  # 196.0 px
    start_fx = x + (cw - cards_w) / 2.0  # Centered in column

    fy_top = ay2 + 7.0

    # Numeric labels come from the designated fold assignment. The 49 colored tiles are
    # a rounded family-composition sketch, rather than individual proteins.
    folds = pd.read_csv(ROOT / 'figure-build/data/outer_folds.csv', dtype={'protein_id': str, 'group_id': str}).drop_duplicates('protein_id')
    meta = pd.read_csv(ROOT / 'data/metadata.csv', dtype={'protein_id': str}).set_index('protein_id')
    folds_data = []
    families = ['CBM2', 'CBM3', 'CBM10', 'CBM64']
    for fold in range(5):
        part = folds[folds.sequence_fold == fold]
        counts = meta.loc[part.protein_id, 'cbm_family'].value_counts().reindex(families, fill_value=0).to_numpy()
        quotas = counts * 49 / counts.sum()
        tiles = np.floor(quotas).astype(int)
        tiles[np.argsort(-(quotas - tiles), kind='stable')[:49 - tiles.sum()]] += 1
        colors = [color for color, count in zip([BLUE, SKY, ORANGE, PURPLE], tiles) for _ in range(count)]
        folds_data.append((f'fold {fold}', len(part), part.group_id.nunique(), FOLD_SHADES[fold], colors))

    for k, (fname, n_cbm, n_cl, fshade, tile_colors) in enumerate(folds_data):
        fx = start_fx + k * (card_w + card_gap)

        # Header text
        out.append(text(fx + card_w / 2, fy_top + 9, fname, 8.4, BLACK, "middle", "bold"))

        # Exact Square Fold Box (36 x 36 px)
        box_y = fy_top + 13
        out.append(rect(fx, box_y, card_w, card_w, fshade, stroke=BLACK, sw=0.9, rx=2.5))

        # 7x7 grid = 49 square tiles
        tile_size = 3.8
        pitch = 4.7
        mx = fx + 2.0
        my = box_y + 2.0

        color_groups: dict[str, list[tuple[float, float]]] = {BLUE: [], SKY: [], ORANGE: [], PURPLE: []}
        for idx_t, col in enumerate(tile_colors):
            col_idx = idx_t % 7
            row_idx = idx_t // 7
            tx = mx + col_idx * pitch
            ty = my + row_idx * pitch
            color_groups[col].append((tx, ty))

        for col, coords in color_groups.items():
            if coords:
                out.append(f'<g fill="{col}">')
                for (tx, ty) in coords:
                    out.append(f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{tile_size:.1f}" height="{tile_size:.1f}" rx="0.5"/>')
                out.append('</g>')

        # Fold sizes: n domains and c sequence clusters, defined in the caption.
        stat_y = box_y + card_w + 10
        out.append(text(fx + card_w / 2, stat_y, f"n = {n_cbm}", 8.0, BLACK, "middle", "bold"))
        out.append(text(fx + card_w / 2, stat_y + 8.5, f"c = {n_cl}", 7.2, MID, "middle"))

    # Legend matching Figure 3a
    leg_y = fy_top + card_w + 39
    lx = x + 6
    out.append(rect(lx, leg_y, 5.0, 5.0, BLUE, rx=1))
    out.append(text(lx + 7.0, leg_y + 4.5, "CBM2", 7.5, BLACK, weight="bold"))

    lx += 50
    out.append(rect(lx, leg_y, 5.0, 5.0, SKY, rx=1))
    out.append(text(lx + 7.0, leg_y + 4.5, "CBM3", 7.5, BLACK, weight="bold"))

    lx += 50
    out.append(rect(lx, leg_y, 5.0, 5.0, ORANGE, rx=1))
    out.append(text(lx + 7.0, leg_y + 4.5, "CBM10", 7.5, BLACK, weight="bold"))

    lx += 47
    out.append(rect(lx, leg_y, 5.0, 5.0, PURPLE, rx=1))
    out.append(text(lx + 7.0, leg_y + 4.5, "CBM64", 7.5, BLACK, weight="bold"))

    out.append('</g>')
    return out


# =========================================================================
# PANEL b: Model and feature comparison
# =========================================================================
def build_panel_b():
    """Panel b: homology-clustered cross-validation and release model specification."""
    x = COLX[1]
    cw = COL_W[1]
    out = ['<g id="panel-b-grouped-evaluation">']

    # Header without subtitle
    out.append(text(x, 24, "b", 15.0, BLACK, "start", "bold"))

    top_y = 50.0

    # 1. Top Section: Outer 5-fold vs Inner 4-fold workflow
    om_x = x + 2
    om_y = top_y + 13
    # Wrap parentheses on 2nd line, move labels up
    out.append(text(om_x + 2, 47.0, "Outer test", 8.2, BLACK, "start", "bold"))
    out.append(text(om_x + 2, 57.0, "(5-fold)", 7.5, BLACK, "start", "bold"))

    sq_size = 8.5
    sq_gap = 1.8
    sq_step = sq_size + sq_gap

    # 5x5 outer grid
    for r in range(5):
        ry = om_y + r * sq_step
        for c in range(5):
            cx_pos = om_x + c * sq_step
            is_heldout = (c == r)
            fill = VERM if is_heldout else FOLD_SHADES[c]
            out.append(f'<rect x="{cx_pos:.1f}" y="{ry:.1f}" width="{sq_size:.1f}" height="{sq_size:.1f}" fill="{fill}" rx="1"/>')

    # Highlight split 5 (dev folds)
    hl_y = om_y + 4 * sq_step - 1
    hl_w = 4 * sq_step - 1
    out.append(rect(om_x - 1, hl_y, hl_w, sq_size + 2, "none", stroke=BLACK, sw=0.9, rx=2))

    # Path to inner loop
    dev_cx = om_x + 2 * sq_step
    in_x = x + 76.0
    in_y = top_y + 14
    turn_x = in_x - 11.0
    out.append(f'<path d="M {dev_cx:.1f} {hl_y + sq_size + 2:.1f} V 122.0 H {turn_x:.1f} V {in_y + 4.5:.1f} H {in_x - 2:.1f}" '
               f'fill="none" stroke="{BLACK}" stroke-width="0.9" stroke-linejoin="round" marker-end="url(#tip-black)"/>')

    # Four models share an outer test fold, each with its own validation role.
    out.append(text(in_x, 47.0, "Train / calibrate", 8.2, GREEN, "start", "bold"))
    out.append(text(in_x, 57.0, "(4 fits)", 7.5, GREEN, "start", "bold"))

    # Purple comparisons badge moved to top right, eliminating empty space left & right
    badge_w = 96.0
    badge_x = x + cw - 2.0 - badge_w  # Ends at x + 244.0 (flush right)
    badge_y = 44.0
    badge_h = 15.0
    badge_cx = badge_x + badge_w / 2.0
    out.append(rect(badge_x, badge_y, badge_w, badge_h, SITE_WASH, stroke=SITE_ACCENT, sw=1.1, rx=7.5))
    out.append(text(badge_cx, badge_y + 10.5, "2,160 cells (6 × 24 × 15)", 6.8, "#454F91", "middle", "bold"))

    row_step = 11.2
    model_w = 4 * sq_step - sq_gap
    for r in range(4):
        ry = in_y + r * row_step
        for c in range(4):
            cx_pos = in_x + c * sq_step
            is_val = (c == r)
            fill = GREEN if is_val else FOLD_SHADES[c]
            out.append(f'<rect x="{cx_pos:.1f}" y="{ry:.1f}" width="{sq_size:.1f}" height="{sq_size:.1f}" fill="{fill}" rx="1"/>')
        out.append(rect(in_x - 1, ry - 1, model_w + 2, sq_size + 2,
                        "none", stroke=GREEN, sw=0.9, rx=1.5))

    # The same three-fold-trained fits score the outer fold, each with its
    # own validation-derived calibration and decision threshold.
    score_x = x + 218.0
    test_w = 23.0
    test_h = 14.0
    line_win_y = in_y + 1.5 * row_step + sq_size / 2
    for r in range(4):
        model_y = in_y + r * row_step + sq_size / 2
        out.append(line(in_x + model_w + 4, model_y, score_x - 3, line_win_y,
                        stroke=VERM, sw=0.9, marker="tip-verm"))

    # Held out square (widened so "Test" text fits completely inside)
    score_cx = score_x + test_w / 2.0
    test_bottom_y = line_win_y + test_h / 2.0
    out.append(rect(score_x, line_win_y - test_h / 2.0, test_w, test_h, VERM, rx=2.5))
    out.append(text(score_cx, line_win_y + 2.5, "Test", 7.4, "#FFFFFF", "middle", "bold"))

    # Route the test fold directly to Test, below both grids
    ho_x = om_x + 4 * sq_step + sq_size / 2
    ho_y = om_y + 4 * sq_step + sq_size
    orange_y = 117.0
    out.append(f'<path d="M {ho_x:.1f} {ho_y:.1f} V {orange_y:.1f} H {score_cx:.1f} V {test_bottom_y + 3.0:.1f}" '
               f'fill="none" stroke="{VERM}" stroke-width="0.9" stroke-dasharray="2.5 1.5" stroke-linejoin="round" marker-end="url(#tip-verm)"/>')

    # 2. Bottom Section: 3-Column Search Space (Polymers, Architectures, Features)
    ty = top_y + 79.0
    col1_w = 48.0   # Polymers
    col2_w = 108.0  # Architectures (2 subcolumns of 52 px)
    col3_w = cw - col1_w - col2_w - 12.0   # Feature sets (~78 px)

    c1_x = x + 2
    c2_x = c1_x + col1_w + 4
    c3_x = c2_x + col2_w + 4

    # Table Column Headers
    out.append(text(c1_x, ty + 10, "Polymers", 8.2, BLACK, "start", "bold"))
    out.append(text(c2_x + 2, ty + 10, "Architectures (24)", 8.2, BLACK, "start", "bold"))
    out.append(text(c3_x + 2, ty + 10, "Feature Sets (4)", 8.2, BLACK, "start", "bold"))

    # Divider lines
    cross_gray = "#E2E8F0"
    out.append(line(x + 2, ty + 15, x + cw - 2, ty + 15, stroke=cross_gray, sw=0.8))
    out.append(line(c2_x - 2, ty + 2, c2_x - 2, ty + 150, stroke=cross_gray, sw=0.8))
    out.append(line(c3_x - 2, ty + 2, c3_x - 2, ty + 150, stroke=cross_gray, sw=0.8))

    # COLUMN 1: Polymers (6 pills with subtle black highlight)
    polymers = ["Avicel", "Chitin", "PS", "LDPE", "PET", "Starch"]
    for p_idx, p_name in enumerate(polymers):
        py = ty + 19 + p_idx * 21.0
        out.append(f'<rect x="{c1_x - 1.0:.1f}" y="{py - 1.0:.1f}" width="{col1_w - 4 + 2.0:.1f}" height="18.0" '
                   f'fill="none" stroke="{BLACK}" stroke-width="1.2" stroke-opacity="0.20" rx="9.0"/>')
        out.append(rect(c1_x, py, col1_w - 4, 16.0, "#FFFFFF", stroke=BLACK, sw=1.1, rx=8.0))
        out.append(text(c1_x + (col1_w - 4) / 2, py + 11.2, p_name, 8.2, BLACK, "middle", "bold"))

    # COLUMN 2: 24 Architectures (Clean unified styling, fixed Random Forest release setup highlighted)
    subcol1_x = c2_x
    subcol_w = (col2_w - 4.0) / 2.0
    models_col1 = [
        ("RF", True),   # the fixed release setup
        ("Extra trees",   False),
        ("AdaBoost",      False),
        ("Tree",          False),
        ("Voting",        False),
        ("Stacking",      False),
        ("XGBoost",       False),
        ("LightGBM",      False),
        ("CatBoost",      False),
        ("Histogram GB",  False),
        ("Linear SVM",    False),
        ("RBF SVM",       False),
    ]

    for m_idx, (m_label, is_hl) in enumerate(models_col1):
        my = ty + 18 + m_idx * 11.2
        if is_hl:
            # Distinct glow / outline highlight for fixed release setup
            out.append(f'<rect x="{subcol1_x - 1.0:.1f}" y="{my - 1.0:.1f}" width="{subcol_w + 2.0:.1f}" height="12.0" '
                       f'fill="none" stroke="#0284C7" stroke-width="1.6" stroke-opacity="0.45" rx="5.0"/>')
            out.append(rect(subcol1_x, my, subcol_w, 10.0, "#E0F2FE", stroke="#0284C7", sw=1.3, rx=4.5))
            out.append(text(subcol1_x + subcol_w / 2, my + 7.5, m_label, 7.2, "#0369A1", "middle", "bold"))
        else:
            out.append(rect(subcol1_x, my, subcol_w, 10.0, "#F8FAFC", stroke="#CBD5E1", sw=0.7, rx=4.5))
            out.append(text(subcol1_x + subcol_w / 2, my + 7.5, m_label, 6.6, "#334155", "middle", "bold"))

    # Subcolumn 2 (12 models) - with "Multinomial" full name
    subcol2_x = c2_x + subcol_w + 4.0
    models_col2 = [
        "Logit (L1)", "Logit (L2)", "Gaussian", "Bernoulli",
        "Multinomial", "LDA", "QDA", "kNN (5)", "kNN (15)",
        "MLP (1)", "MLP (2)", "MLP (3)"
    ]

    for m_idx, m_label in enumerate(models_col2):
        my = ty + 18 + m_idx * 11.2
        out.append(rect(subcol2_x, my, subcol_w, 10.0, "#F8FAFC", stroke="#CBD5E1", sw=0.7, rx=4.5))
        out.append(text(subcol2_x + subcol_w / 2, my + 7.5, m_label, 6.6, "#334155", "middle", "bold"))

    # COLUMN 3: Feature Sets (4 pills) - with larger, bold typography
    feature_pills = [
        ("Composition",     "AAC (21)",  "#0284C7", "#E0F2FE", "#0369A1", True),
        ("Adjacent pairs",  "Pair (36)", "#DC2626", "#FEE2E2", "#991B1B", True),
        ("Physicochemical",      "Phys (15)", "#CBD5E1", "#F8FAFC", "#475569", False),
        ("Class fractions", "Class (6)", "#CBD5E1", "#F8FAFC", "#475569", False),
    ]

    f_h = 25.0
    f_step = 33.0
    for f_idx, (f_l1, f_l2, f_col, f_bg, t_col, is_hl) in enumerate(feature_pills):
        fy = ty + 19 + f_idx * f_step
        if is_hl:
            out.append(f'<rect x="{c3_x - 1.0:.1f}" y="{fy - 1.0:.1f}" width="{col3_w - 2 + 2.0:.1f}" height="{f_h + 2.0:.1f}" '
                       f'fill="none" stroke="{f_col}" stroke-width="1.6" stroke-opacity="0.45" rx="6.0"/>')
            out.append(rect(c3_x, fy, col3_w - 2, f_h, f_bg, stroke=f_col, sw=1.3, rx=5.0))
            out.append(text(c3_x + (col3_w - 2) / 2, fy + 11.0, f_l1, 7.4, t_col, "middle", "bold"))
            out.append(text(c3_x + (col3_w - 2) / 2, fy + 20.2, f_l2, 6.6, f_col, "middle", "bold"))
        else:
            out.append(rect(c3_x, fy, col3_w - 2, f_h, f_bg, stroke=f_col, sw=0.8, rx=5.0))
            out.append(text(c3_x + (col3_w - 2) / 2, fy + 11.0, f_l1, 7.4, t_col, "middle", "bold"))
            out.append(text(c3_x + (col3_w - 2) / 2, fy + 20.2, f_l2, 6.6, "#64748B", "middle", "bold"))

    out.append('</g>')
    return out


# =========================================================================
# PANEL c: Final model selection (Real runs.csv Dots & Shipped AUCs)
# =========================================================================
def build_panel_c():
    """Panel c: Multi-target campaign with real 100-seed dot values, no border, compact."""
    x = COLX[2]
    cw = COL_W[2]
    out = ['<g id="panel-c-seeds">']

    # Header with 2 lines matching Panel a styling to fit tightened column
    out.append(text(x, 22, "c", 15.0, BLACK, "start", "bold"))

    # Load REAL seed runs from runs.csv and registry
    runs_file = ROOT / "figure-build/campaign/runs.csv"
    reg_file = ROOT / "models" / "registry_trained_models.json"

    runs_df = pd.read_csv(runs_file)
    reg_data = json.loads(reg_file.read_text())

    # 6 Polymers
    target_keys = ["avicel", "chitin", "ps", "ldpe", "pet", "starch"]
    target_labels = {
        "avicel": "Avicel", "chitin": "Chitin", "ps": "PS",
        "ldpe": "LDPE", "pet": "PET", "starch": "Starch"
    }

    top_y = 50.0

    # Compact axis geometry: maps AUC [0.38, 0.75] to X pixels
    # Shifted start to x + 30.0 to prevent text overlap with polymer labels
    x_axis_start = x + 30.0
    axis_span = 72.0
    x_axis_end = x_axis_start + axis_span

    def auc_to_x(auc_val: float) -> float:
        norm = (auc_val - 0.38) / (0.75 - 0.38)
        return x_axis_start + norm * axis_span

    lane_h = 25.0
    start_lane_y = top_y + 17.0

    # Seed rng for reproducible visual jittering matching the campaign figure
    rng = np.random.default_rng(11)

    for i, p_key in enumerate(target_keys):
        pname = target_labels[p_key]
        ly = start_lane_y + i * lane_h

        # Extract authentic data
        s_data = runs_df[runs_df.polymer == p_key]
        shipped_id = reg_data["models"][p_key]["run_id"]
        shipped_row = s_data[s_data.run_id == shipped_id].iloc[0]
        shipped_auc = float(shipped_row.auc)
        mean_auc = float(s_data.auc.mean())
        lo_pct, hi_pct = float(np.percentile(s_data.auc, 5)), float(np.percentile(s_data.auc, 95))

        # Lane divider
        if i > 0:
            out.append(line(x + 2, ly - 7.5, x + cw - 2, ly - 7.5, stroke="#F3F4F6", sw=0.6))

        # Target label
        out.append(text(x + 2, ly + 3.5, pname, 8.2, BLACK, "start", "bold"))

        # Base track line
        out.append(line(x_axis_start, ly, x_axis_end, ly, stroke="#E5E7EB", sw=0.8))

        # 5th-95th Percentile range bar (matching the campaign figure)
        lo_x = auc_to_x(lo_pct)
        hi_x = auc_to_x(hi_pct)
        out.append(line(lo_x, ly, hi_x, ly, stroke=MID, sw=2.0))

        # REAL 100 DOT VALUES plotted with reproducible vertical jitter
        jitters = rng.uniform(-2.5, 2.5, len(s_data))
        for (dot_auc, jit) in zip(s_data.auc, jitters):
            sx = auc_to_x(float(dot_auc))
            sy = ly + float(jit)
            out.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="1.3" fill="{SKY}" opacity="0.45"/>')

        # Real Mean Notch
        mx_pos = auc_to_x(mean_auc)
        out.append(line(mx_pos, ly - 4.0, mx_pos, ly + 4.0, stroke=BLACK, sw=1.3))

        # Shipped Release Model: Prominent purple diamond (◆) at real shipped AUC matching website theme
        rx_pos = auc_to_x(shipped_auc)
        diamond_d = f"M {rx_pos:.1f} {ly-3.8:.1f} L {rx_pos+3.8:.1f} {ly:.1f} L {rx_pos:.1f} {ly+3.8:.1f} L {rx_pos-3.8:.1f} {ly:.1f} Z"
        # Halo in site purple
        out.append(f'<circle cx="{rx_pos:.1f}" cy="{ly:.1f}" r="4.2" fill="none" stroke="{SITE_ACCENT}" stroke-width="0.8" stroke-dasharray="1.5 1.5"/>')
        out.append(f'<path d="{diamond_d}" fill="{SITE_ACCENT}" stroke="{BG_WHITE}" stroke-width="0.8"/>')

        # Shipped AUC score placed directly below the release diamond mark, shifted down with zero overlap on seeds or halo
        out.append(text(rx_pos, ly + 12.0, f"{shipped_auc:.3f}", 7.2, SITE_ACCENT, "middle", "bold", font=MONO_FONT))

    # Axis guidelines
    axis_y = start_lane_y + 6 * lane_h - 2
    x_chance = auc_to_x(0.50)
    out.append(line(x_chance, start_lane_y - 6, x_chance, axis_y, stroke="#9CA3AF", sw=0.8, dash="2 2"))
    out.append(text(x_chance, axis_y + 10, "0.50", 7.4, MID, "middle", "bold"))

    x_75 = auc_to_x(0.75)
    out.append(line(x_75, axis_y - 3, x_75, axis_y + 3, stroke="#9CA3AF", sw=0.8))
    out.append(text(x_75, axis_y + 10, "0.75", 7.4, MID, "middle", "bold"))
    out.append(text((x_axis_start + x_axis_end) / 2, axis_y + 20, "Test AUC", 7.2, MID, "middle", "bold"))

    # Legend: every mark in the lanes is named (two rows)
    leg_y = axis_y + 28
    x2 = x + 75.0
    out.append(f'<path d="M {x + 3} {leg_y + 1.5} L {x + 7} {leg_y + 5.5} L {x + 3} {leg_y + 9.5} L {x - 1} {leg_y + 5.5} Z" fill="{SITE_ACCENT}"/>')
    out.append(text(x + 10, leg_y + 7.5, "Released model", 7.0, SITE_ACCENT, "start", "bold"))
    out.append(f'<circle cx="{x2:.1f}" cy="{leg_y + 5.5:.1f}" r="2.0" fill="{SKY}"/>')
    out.append(text(x2 + 6, leg_y + 7.5, "Seeds", 7.0, MID))
    out.append(line(x + 3, leg_y + 15.0, x + 3, leg_y + 22.0, stroke=BLACK, sw=1.3))
    out.append(text(x + 10, leg_y + 20.5, "Mean", 7.0, MID))
    out.append(line(x2 - 4, leg_y + 18.5, x2 + 4, leg_y + 18.5, stroke=MID, sw=2.0))
    out.append(text(x2 + 6, leg_y + 20.5, "5–95%", 7.0, MID))

    out.append('</g>')
    return out


# =========================================================================
# PANEL d: Web prediction tool
# =========================================================================
def build_panel_d():
    """Panel d: Web prediction tool."""
    x = COLX[3]
    cw = COL_W[3]
    out = ['<g id="panel-d-predictor">']

    # Header without subtitle
    out.append(text(x, 24, "d", 15.0, BLACK, "start", "bold"))

    top_y = 50.0

    # Browser Window Frame (ends right below polymer cards, eliminating excess whitespace)
    frame_h = 199.0
    out.append(rect(x, top_y, cw, frame_h, BG_WHITE, stroke="#D1D5DB", sw=0.8, rx=4))

    # macOS Browser Title Bar
    out.append(rect(x, top_y, cw, 17, "#F9FAFB", rx=4))
    out.append(line(x, top_y + 17, x + cw, top_y + 17, stroke="#E5E7EB", sw=0.8))

    # Window dots
    out.append(f'<circle cx="{x + 8:.1f}" cy="{top_y + 8.5:.1f}" r="2.4" fill="#EF4444"/>')
    out.append(f'<circle cx="{x + 15:.1f}" cy="{top_y + 8.5:.1f}" r="2.4" fill="#F59E0B"/>')
    out.append(f'<circle cx="{x + 22:.1f}" cy="{top_y + 8.5:.1f}" r="2.4" fill="#10B981"/>')

    # URL bar with centered "pythia-website"
    bar_x = x + 32
    bar_w = cw - 40
    out.append(rect(bar_x, top_y + 3.0, bar_w, 11, BG_WHITE, stroke="#E5E7EB", sw=0.7, rx=2.5))
    out.append(text(bar_x + bar_w / 2, top_y + 11.0, "pythia-website", 7.0, SITE_MID, "middle", font=MONO_FONT))

    # Hero Prompt (website H1)
    hy = top_y + 26
    out.append(text(x + 8, hy + 2, "Predict CBM–polymer binding", 10.5, SITE_INK, "start", "bold", font=SERIF_FONT))

    # Sequence Input Textarea
    ty = hy + 8
    out.append(rect(x + 8, ty, cw - 16, 25, BG_WHITE, stroke=SITE_LINE, sw=0.8, rx=2))
    out.append(text(x + 12, ty + 9.5, ">candidate_01 (76 aa)", 7.2, SITE_MID, font=MONO_FONT))
    out.append(text(x + 12, ty + 19.5, "SFNSDWGQGYCMNVTVTNPHAG...", 7.2, SITE_INK, font=MONO_FONT))

    # Target polymer selector: 7 full-word buttons fitting 180 px
    py = ty + 29

    btn_specs = [
        ("All",    15.0),
        ("Avicel", 30.0),
        ("Chitin", 29.0),
        ("PS",     15.0),
        ("LDPE",   25.0),
        ("PET",    20.0),
        ("Starch", 29.0),
    ]
    btn_gap = 2.8
    btn_h = 13.0
    btn_x0 = x + 8.0
    curr_bx = btn_x0

    for b_name, b_w in btn_specs:
        is_active = (b_name == "Avicel")

        if is_active:
            out.append(rect(curr_bx, py, b_w, btn_h, SITE_WASH, stroke=SITE_ACCENT, sw=0.9, rx=2))
            out.append(text(curr_bx + b_w / 2, py + 9.5, b_name, 6.6, SITE_ACCENT, "middle", "bold"))
        else:
            out.append(rect(curr_bx, py, b_w, btn_h, BG_WHITE, stroke=SITE_LINE, sw=0.8, rx=2))
            out.append(text(curr_bx + b_w / 2, py + 9.5, b_name, 6.6, SITE_MID, "middle", "bold"))
        curr_bx += b_w + btn_gap

    # Active Single-Candidate Prediction Card (Compact layout with top-right verdict badge)
    ry = py + 17.0
    rw = cw - 16
    rh = 52.0
    out.append(rect(x + 8, ry, rw, rh, "#FCFCF9", stroke=SITE_LINE, sw=0.8, rx=3))

    # Header with Avicel and model test AUC matching website styling and Panel c
    out.append(text(x + 14, ry + 11.5, "Avicel", 9.2, SITE_INK, "start", "bold"))
    out.append(rect(x + 50, ry + 3.0, 58, 12.0, SITE_WASH, stroke=SITE_ACCENT, sw=0.8, rx=2.5))
    out.append(text(x + 79, ry + 11.5, "AUC 0.734", 7.4, SITE_ACCENT, "middle", "bold", font=MONO_FONT))

    # Verdict badge moved to the top right of the card
    pill_w = 58.0
    pill_h = 13.0
    pill_x = x + 8 + rw - pill_w - 6.0
    pill_y = ry + 2.5
    out.append(rect(pill_x, pill_y, pill_w, pill_h, DECISION_BIND_BG, stroke=DECISION_BIND_BORDER, sw=0.85, rx=3.0))
    out.append(f'<path d="M {pill_x + 5.5:.1f} {pill_y + 6.5:.1f} L {pill_x + 8.0:.1f} {pill_y + 9.3:.1f} L {pill_x + 13.0:.1f} {pill_y + 3.3:.1f}" '
               f'fill="none" stroke="{DECISION_BIND_TEXT}" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>')
    out.append(text(pill_x + 16.0, pill_y + 9.5, "Binding", 7.6, DECISION_BIND_TEXT, "start", "bold"))

    # Score row: Probability score
    py_score = ry + 16
    out.append(text(x + 14, py_score + 13.0, "0.684", 16.5, SITE_INK, "start", "bold", font=MONO_FONT))

    # Calibrated Probability Track Rail
    track_y = py_score + 18.0
    tx = x + 16
    tw = rw - 16

    # Track Rail
    out.append(rect(tx, track_y + 3, tw, 2, SITE_LINE, rx=1))

    # Saved Avicel decision threshold (probability scale): 0.618 in models/registry_trained_models.json
    b_rate = 0.618
    b_pos = tx + tw * b_rate
    out.append(line(b_pos, track_y - 2, b_pos, track_y + 8, stroke=SITE_MID, sw=0.9, dash="2 1.5"))
    out.append(text(b_pos, track_y + 14.5, "0.62", 6.8, SITE_MID, "middle", "bold"))

    t_rate = b_rate
    t_pos = b_pos

    # Active span
    p_rate = 0.684
    p_pos = tx + tw * p_rate
    span_w = p_pos - b_pos
    if span_w > 0:
        out.append(rect(b_pos, track_y + 2, span_w, 4, SITE_ACCENT, rx=1))

    # Ball marker
    out.append(f'<circle cx="{p_pos:.1f}" cy="{track_y + 4:.1f}" r="3.6" fill="{SITE_ACCENT}" stroke="{BG_WHITE}" stroke-width="0.9"/>')
    out.append(text(p_pos + 8.0, track_y + 14.5, "0.68", 7.4, SITE_ACCENT, "start", "bold"))

    # Other polymers header
    qy = ry + rh + 6
    out.append(text(x + 8, qy + 6, "Other polymers", 8.4, SITE_INK, "start", "bold"))

    q_items = [
        ("PS",     "0.59", "Binding",    True),
        ("Chitin", "0.66", "Binding",    True),
        ("PET",    "0.22", "No binding", False),
        ("Starch", "0.31", "No binding", False),
    ]

    qw = (rw - 9.0) / 4.0
    card_h = 45.0
    badge_w = 37.0
    badge_h = 11.5

    for idx_q, (q_name, q_val, q_note, is_bind) in enumerate(q_items):
        qx = x + 8 + idx_q * (qw + 3.0)
        out.append(rect(qx, qy + 10, qw, card_h, BG_WHITE, stroke=SITE_LINE, sw=0.7, rx=2.5))
        # Aligned as middle
        out.append(text(qx + qw / 2, qy + 20.0, q_name, 7.5, SITE_INK, "middle", "bold"))
        out.append(text(qx + qw / 2, qy + 31.0, q_val, 7.0, SITE_INK, "middle", "bold", font=MONO_FONT))

        # Status badge aligned as middle
        bx = qx + (qw - badge_w) / 2.0
        by = qy + 36.5
        if is_bind:
            out.append(rect(bx, by, badge_w, badge_h, DECISION_BIND_BG, stroke=DECISION_BIND_BORDER, sw=0.85, rx=2.5))
            out.append(text(qx + qw / 2, by + 8.5, q_note, 5.8, DECISION_BIND_TEXT, "middle", "bold"))
        else:
            out.append(rect(bx, by, badge_w, badge_h, "#F1F5F9", stroke="#CBD5E1", sw=0.85, rx=2.5))
            out.append(text(qx + qw / 2, by + 8.5, q_note, 5.5, "#475569", "middle", "bold"))

    out.append('</g>')
    return out


# =========================================================================
# MAIN FIGURE ASSEMBLER
# =========================================================================
def build(make_pdf: bool | None = None) -> tuple[Path, Path]:
    if make_pdf is None:
        make_pdf = os.environ.get("PYTHIA_NO_PDF") != "1"
    b = []

    # 4 Panels: [a: Dataset & Folds, b: Architecture & Features, c: Final Selection, d: Web Tool]
    b += build_panel_a()
    b += build_panel_b()
    b += build_panel_c()
    b += build_panel_d()
    for index in range(3):
        b += make_arrow(index)

    # SVG Root with Defs
    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{VB_W}" height="{VB_H}" viewBox="0 0 {VB_W} {VB_H}">
<defs>
  <marker id="tip-black" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M2 1L8 5L2 9" fill="none" stroke="{BLACK}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
  <marker id="tip-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M2 1L8 5L2 9" fill="none" stroke="#94A3B8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
  <marker id="tip-verm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M2 1L8 5L2 9" fill="none" stroke="{VERM}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
  <marker id="tip-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M2 1L8 5L2 9" fill="none" stroke="{GREEN}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
</defs>
<rect width="{VB_W}" height="{VB_H}" fill="#FFFFFF"/>
""" + "\n".join(b) + "\n</svg>\n"

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_svg = FIG_DIR / "figure1_framework.svg"
    out_svg.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_svg}")

    out_png = FIG_DIR / "figure1_framework.png"
    converter = shutil.which("rsvg-convert")
    export_env = dict(os.environ)
    export_env.setdefault("SOURCE_DATE_EPOCH", "0")
    png_command = ([converter, "-z", "6", str(out_svg), "-o", str(out_png)]
                   if converter else ["inkscape", str(out_svg), "-o", str(out_png),
                                      "--export-dpi=300"])
    subprocess.run(png_command, check=True, capture_output=True, env=export_env)

    if make_pdf:
        out_pdf = FIG_DIR / "figure1_framework.pdf"
        pdf_command = ([converter, "-f", "pdf", str(out_svg), "-o", str(out_pdf)]
                       if converter else ["inkscape", str(out_svg), "-o", str(out_pdf)])
        subprocess.run(pdf_command, check=True, capture_output=True, env=export_env)

    # Carry the exact SVG source version so SVG-only changes cannot pass the gate.
    from PIL import Image, PngImagePlugin
    import hashlib
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("SourceSVG_SHA256", hashlib.sha256(out_svg.read_bytes()).hexdigest())
    with Image.open(out_png) as image:
        image.load()
        image.save(out_png, pnginfo=metadata)

    print("Done! Canonical Figure 1 (figure1_framework) generated successfully.")
    return out_svg, out_png


if __name__ == "__main__":
    build()
