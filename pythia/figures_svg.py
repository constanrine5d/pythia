"""Generate the grouped-fold validation schematic as SVG, PNG and PDF.

Counts and fold memberships come from the saved analytical tables. Whole sequence
clusters remain in one fold; the diagram shows both domain and cluster counts.
The palette is shared with the analysis plots in pythia.figures.

    python -m pythia.figures_svg
"""
from __future__ import annotations

import subprocess
import json
import math
import os
import posixpath
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

from pythia.seeds import SPLIT_SEED

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DERIVED = ROOT / "figure-build/data"
OUT = Path(os.environ.get("PYTHIA_FIGURE_OUT", ROOT / "publication/figures"))
STEM = "grouped_fold_schematic"

# Shared analysis-figure palette.
BLUE, SKY, GREEN, ORANGE, VERM, PURPLE = (
    "#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7")
INK, MID, LIGHT, PALE = "#202124", "#6B7280", "#D1D5DB", "#F3F4F6"

FAMS = ["CBM2", "CBM3", "CBM10", "CBM64"]
FAM_COL = dict(zip(FAMS, [BLUE, SKY, ORANGE, PURPLE]))

# Fold roles must not borrow a family color: panel a spends BLUE, SKY, ORANGE and
# PURPLE on the four families, so a green-gray-vermillion set keeps the two readings
# apart. GRAY is pythia.figures' CLASS_COL['S'], VERM and GREEN are Okabe-Ito, so the
# whole figure stays color-vision-safe.
GRAY = "#9CA3AF"
DEV, VAL, TEST = GRAY, GREEN, VERM
# One shade of gray per fold, so a fold keeps its identity when the boxed round is
# expanded into the inner board: the inner columns carry the same shades as the four
# development squares they came from.
SHADES = ["#E2E5EA", "#CFD4DB", "#BBC2CB", "#A6AEB9", "#919AA7"]


def _tint(base: str, keep: float) -> str:
    """`base` pulled toward white; keep=1 is base, keep=0 is white."""
    return "#%02X%02X%02X" % tuple(
        round(255 - (255 - int(base[k:k + 2], 16)) * keep) for k in (1, 3, 5))


# A fold box in panel a is a hundred times the area of a 26 px square, and the same
# gray reads far heavier there. The box ramp is therefore the square ramp pulled
# toward white, the darkest fold ending at a third of its weight in panel b.
BOX_SHADES = [_tint(SHADES[-1], 0.08 + (0.33 - 0.08) * i / 4) for i in range(5)]

W = 760
CARD_X, CARD_W, INSET = 24, 872, 20
CX, CW = CARD_X + INSET, CARD_W - 2 * INSET


def esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def txt(x, y, s, cls="f3-ts", anchor="start", fill=None) -> str:
    # Inline style, not a fill attribute: a presentation attribute loses to the class
    # rule in <style>, which would silently repaint every colored label gray.
    color = f' style="fill:{fill}"' if fill else ""
    return (f'<text class="{cls}" x="{x:g}" y="{y:g}" text-anchor="{anchor}"{color}>'
            f'{esc(s)}</text>')


def card(y, h, title, sub) -> list[str]:
    out = [f'<rect class="f3-card" x="{CARD_X}" y="{y:g}" width="{CARD_W}" '
           f'height="{h:g}" rx="10"/>',
           txt(CX, y + 30, title, "f3-h"),
           txt(CX, y + 48, sub, "f3-ts", fill=MID)]
    return out


def cell(x, y, w, h, fill, label=None, dark_text=True, dashed=False) -> list[str]:
    stroke = f'stroke="{LIGHT}" stroke-dasharray="3 3"' if dashed else 'stroke="none"'
    out = [f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="3" '
           f'fill="{fill}" {stroke}/>']
    if label:
        out.append(txt(x + w / 2, y + h / 2 + 4, label, "f3-cell", "middle",
                       INK if dark_text else "#FFFFFF"))
    return out


def board_frame(x, y, w, h, fill="#FFFFFF") -> str:
    return (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="6" '
            f'fill="{fill}" stroke="{INK}" stroke-width="1.1"/>')


def fold_headers(x0, y, pitch, w, n=5) -> list[str]:
    return [txt(x0 + i * pitch + w / 2, y, f"fold {i}", "f3-ts", "middle", MID)
            for i in range(n)]


def swatch(x, y, color, label, dashed=False) -> list[str]:
    stroke = f'stroke="{LIGHT}" stroke-dasharray="3 3"' if dashed else 'stroke="none"'
    return [f'<rect x="{x:g}" y="{y:g}" width="12" height="12" rx="2" '
            f'fill="{color}" {stroke}/>',
            txt(x + 18, y + 10, label, "f3-ts", fill=MID)]


def load():
    meta = pd.read_csv(DATA / "metadata.csv", dtype={"protein_id": str})
    groups = pd.read_csv(DERIVED / "sequence_groups.csv", dtype={"protein_id": str})
    folds = pd.read_csv(DERIVED / "outer_folds.csv",
                        dtype={"protein_id": str, "group_id": str})
    if folds.groupby("protein_id").sequence_fold.nunique().max() != 1:
        raise ValueError("A protein occurs in multiple folds")
    if folds.groupby("group_id").sequence_fold.nunique().max() != 1:
        raise ValueError("A sequence cluster spans folds")
    if set(meta.protein_id) != set(folds.protein_id):
        raise ValueError("Fold assignment and dataset differ")
    assignment = (folds[["protein_id", "group_id", "sequence_fold"]]
                  .drop_duplicates("protein_id").set_index("protein_id"))
    joined = meta.set_index("protein_id").join(assignment, how="inner")
    return meta, groups, joined


SQ, SGAP = 26, 6                      # one square per fold


def board_size(ncol, nrow):
    return (ncol * SQ + (ncol - 1) * SGAP + 20,
            nrow * SQ + (nrow - 1) * SGAP + 20)


def square_board(x, y, ncol, nrow, color_of, headers=True, label_of=None,
                 number_cls="f3-ts", number_fill=MID) -> list[str]:
    """A frame of squares: one column per fold, one row per round.

    The rule between rows is what makes it read as a stack of separate rounds rather
    than one grid, so the held-out square visibly walks across the board. Columns carry
    the fold index (0-4, as in sequence_fold); rows are numbered from one so that a row
    number is never mistaken for a fold.
    """
    w, h = board_size(ncol, nrow)
    out = [board_frame(x, y, w, h)]
    if headers:
        out += [txt(x + 10 + c * (SQ + SGAP) + SQ / 2, y - 8, str(c), number_cls,
                    "middle", number_fill) for c in range(ncol)]
    out += [txt(x - 8, y + 10 + r * (SQ + SGAP) + SQ / 2 + 4, str(r + 1), number_cls,
                "end", number_fill) for r in range(nrow)]
    for r in range(nrow):
        for c in range(ncol):
            out += cell(x + 10 + c * (SQ + SGAP), y + 10 + r * (SQ + SGAP),
                        SQ, SQ, color_of(r, c),
                        label_of(r, c) if label_of else None)
        if r:
            rule = y + 10 + r * (SQ + SGAP) - SGAP / 2
            out.append(f'<line x1="{x + 4:g}" y1="{rule:g}" x2="{x + w - 4:g}" '
                       f'y2="{rule:g}" stroke="{LIGHT}" stroke-width="0.6"/>')
    return out


def figure_heldout() -> Path:
    meta, groups, joined = load()
    n_domains, n_clusters = len(meta), groups.group_id.nunique()
    per_fold = joined.groupby("sequence_fold").size()
    clusters_per_fold = joined.groupby("sequence_fold").group_id.nunique()
    table = (joined.groupby(["sequence_fold", "cbm_family"]).size()
             .unstack(fill_value=0).reindex(columns=FAMS, fill_value=0))
    totals = {f: int((joined.cbm_family == f).sum()) for f in FAMS}

    clustering = json.loads((DERIVED / "sequence_clustering.json").read_text())
    n_folds = len(per_fold)
    if list(per_fold.index) != list(range(len(SHADES))):
        raise ValueError("This schematic requires the configured five-fold design")
    M = 24
    body: list[str] = []

    # ── a ─────────────────────────────────────────────────── proteins into folds
    NC, TILE, TGAP, BPAD = 12, 7, 1.5, 8
    NR = math.ceil(int(per_fold.max()) / NC)
    box_w = NC * TILE + (NC - 1) * TGAP + 2 * BPAD
    box_h = NR * TILE + (NR - 1) * TGAP + 2 * BPAD
    box_gap = 26
    bx0 = M + (W - 2 * M - (5 * box_w + 4 * box_gap)) / 2

    body.append(txt(bx0, 26, "a", "f3-lbl", fill=INK))
    label_y, box_y = 52, 60
    for k in range(5):
        x = bx0 + k * (box_w + box_gap)
        body.append(txt(x + box_w / 2, label_y, f"fold {k}", "f3-h", "middle", INK))
        body.append(board_frame(x, box_y, box_w, box_h, BOX_SHADES[k]))
        j = 0
        for fam in FAMS:
            n = int(table.loc[k, fam])
            if not n:
                continue
            tiles = []
            for _ in range(n):
                r, c = divmod(j, NC)
                tiles.append(f'<rect class="tile" x="{x + BPAD + c * (TILE + TGAP):g}" '
                             f'y="{box_y + BPAD + r * (TILE + TGAP):g}"/>')
                j += 1
            body.append(f'<g fill="{FAM_COL[fam]}">' + "".join(tiles) + "</g>")
        body.append(txt(x + box_w / 2, box_y + box_h + 18,
                        f"{int(per_fold[k])} CBMs", "f3-ts", "middle", INK))
        body.append(txt(x + box_w / 2, box_y + box_h + 33,
                        f"{int(clusters_per_fold[k])} homology clusters", "f3-ts", "middle", MID))

    fam_y = box_y + box_h + 52
    lx = bx0
    for fam in FAMS:
        label = f"{fam} ({totals[fam]})"
        body += swatch(lx, fam_y, FAM_COL[fam], label)
        lx += 18 + len(label) * 6.4 + 28

    # ── b ─────────────────────────── one outer rotation and its four distinct fits
    W5, H5 = board_size(5, 5)
    W4, H4 = board_size(4, 4)
    row_top = fam_y + 46
    head_y = row_top + 24
    top = head_y + 8
    # Center the retained workflow under the dataset, without a duplicate rotation.
    cx = (W - 680) / 2 + 10
    ix = cx + 258
    inner_top = top + (H5 - H4) / 2
    mid_y = inner_top + H4 / 2

    body.append(txt(cx - 15, row_top, "b", "f3-lbl", fill=INK))
    body += square_board(
        cx, top, 5, 5, lambda r, c: TEST if c == r else SHADES[c],
        # only the expanded round names its folds; elsewhere the shade is enough
        label_of=lambda r, c: str(c) if r == 4 and c < 4 else None)
    body += square_board(ix, inner_top, 4, 4, lambda r, c: VAL if c == r else SHADES[c],
                         number_cls="f3-cell", number_fill=INK)

    # A row is one three-fold-trained model with its own calibration fold.
    # Separate outlines prevent the four rows reading as one pooled model.
    body.append(txt(ix + W4 / 2, inner_top - 31, "4 trained models",
                    "f3-ts", "middle", INK))
    for r in range(4):
        row_y = inner_top + 10 + r * (SQ + SGAP)
        body.append(f'<rect id="trained-model-{r}" x="{ix + 8:g}" '
                    f'y="{row_y - 2:g}" width="{4 * SQ + 3 * SGAP + 4:g}" '
                    f'height="{SQ + 4:g}" rx="4" fill="none" stroke="{VAL}" '
                    f'stroke-width="1.3"/>')

    # Expand one outer round into its inner validation turns. The outer fold
    # supplies evaluation labels after training and calibration are fixed.
    hx0 = cx + 10 - 3
    hx1 = cx + 10 + 3 * (SQ + SGAP) + SQ + 3
    hy = top + 10 + 4 * (SQ + SGAP)
    body.append(f'<rect x="{hx0:g}" y="{hy - 3:g}" width="{hx1 - hx0:g}" '
                f'height="{SQ + 6}" rx="4" fill="none" stroke="{INK}" '
                f'stroke-width="1.1"/>')
    elbow_y = top + H5 + 16
    body.append(f'<path d="M {(hx0 + hx1) / 2:g} {hy + SQ + 4:g} V {elbow_y:g} '
                f'H {ix - 44:g} V {mid_y:g} H {ix - 5:g}" fill="none" '
                f'stroke="{INK}" stroke-width="1.1" stroke-linecap="round" '
                f'stroke-linejoin="round" marker-end="url(#arrow)"/>')

    # Every outlined model is evaluated separately on this same outer fold.
    y_win = mid_y
    sx = cx + 600
    sy = y_win - SQ / 2
    body += cell(sx, sy, SQ, SQ, TEST)
    tx = cx + 10 + 4 * (SQ + SGAP)
    ty = top + 10 + 4 * (SQ + SGAP)
    route_y = top + H5 + 34
    body.append(f'<path d="M {tx + SQ / 2:g} {ty + SQ:g} V {route_y:g} '
                f'H {sx + SQ / 2:g} V {sy + SQ + 6:g}" fill="none" stroke="{TEST}" '
                f'stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" '
                f'marker-end="url(#arrow)"/>')
    body.append(txt((tx + SQ / 2 + sx + SQ / 2) / 2, route_y + 16,
                    "excluded from training and calibration", "f3-ts", "middle", TEST))
    for r in range(4):
        row_mid = inner_top + 10 + r * (SQ + SGAP) + SQ / 2
        target_y = y_win - 9 + r * 6
        body.append(f'<path id="model-{r}-outer-test" '
                    f'd="M {ix + W4 + 6:g} {row_mid:g} L {sx - 6:g} {target_y:g}" '
                    f'fill="none" stroke="{TEST}" stroke-width="1.2" '
                    f'marker-end="url(#test-arrow)"/>')
    body.append(f'<text class="f3-ts" x="{ix + W4 / 2:g}" '
                f'y="{inner_top + H4 + 22:g}" text-anchor="middle">'
                f'<tspan style="fill:{MID}">3 train,</tspan>'
                f'<tspan style="fill:{VAL}" dx="4">1 calibrates</tspan></text>')
    body.append(txt(sx + SQ + 6, y_win + 4, "Test", "f3-ts", "start", TEST))

    legend_y = route_y + 40
    lx = cx
    # Validation sets the calibration and threshold; the outer fold is evaluation only.
    ramp = "".join(f'<rect x="{lx + i * 12.4:g}" y="{legend_y}" width="11" '
                   f'height="12" rx="2" fill="{c}"/>' for i, c in enumerate(SHADES))
    body.append(ramp)
    label = "training folds"
    body.append(txt(lx + 5 * 12.4 + 6, legend_y + 10, label, "f3-ts", fill=MID))
    body += swatch(cx, legend_y + 22, VAL, "Validation fold")
    body += swatch(cx + 420, legend_y + 22, TEST,
                   "Test fold")
    height = int(legend_y + 22 + 12 + 24)
    svg = _document(height, body)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{STEM}.svg"
    path.write_text(svg)

    absent = {f: int((table[f] == 0).sum()) for f in FAMS if (table[f] == 0).any()}
    biggest = max(FAMS[2:], key=lambda f: int(table[f].max()))
    missing_text = "; ".join(f"{fam} is absent from {count} folds"
                             for fam, count in absent.items())
    caption = (
        f"Figure 3. Five-fold homology-clustered cross-validation with inner calibration and threshold determination. "
        f"(a) The {n_domains} domains form {n_clusters} MMseqs2 clusters, assigned intact to five folds "
        f"using seed {SPLIT_SEED}; tiles identify CBM family, with domain and cluster counts below. "
        "Cluster-disjointness does not guarantee a maximum identity for every cross-fold pair. "
        "(b) Each fold takes one turn as the outer test fold. The expanded round has four fits "
        "per classifier–feature setup, each enclosed by its own green outline: three gray folds train, "
        "and the green validation fold fits that model's Platt calibration and MCC threshold. "
        "The four orange arrows show separate evaluations on the same untouched outer fold, "
        "without pooled calibration or a four-fold refit. Repeating over five outer folds gives "
        "20 test evaluations per setup. "
        "Reported AUC is their arithmetic mean, rather than AUC of averaged predictions. No architecture "
        "or feature combination is selected inside a fold. Stochastic architectures average the five "
        "recorded estimator seeds within a fit. The separate 100-seed campaign uses the same "
        "three-training/one-validation/one-test fold roles with one forest per polymer/run.\n")
    (OUT / f"{STEM}.caption.txt").write_text(caption)
    print(f"wrote {path}  ({W} x {height}) + caption")
    return path


def _document(height: int, body: list[str]) -> str:
    joined = "\n".join(body)
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}"
     viewBox="0 0 {W} {height}" role="img" aria-labelledby="t d">
<title id="t">How the CBM dataset is held out</title>
<desc id="d">Proteins are allocated to cluster-disjoint folds. Every fixed setup has four three-fold fits per outer round. Each fit uses its own
validation fold for calibration and threshold determination, and predicts the untouched outer fold.</desc>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6"
 markerHeight="6" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none"
 stroke="context-stroke" stroke-width="1.4" stroke-linecap="round"
 stroke-linejoin="round"/></marker>
<marker id="test-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5"
 markerHeight="4.5" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none"
 stroke="context-stroke" stroke-width="1.4" stroke-linecap="round"
 stroke-linejoin="round"/></marker></defs>
<style>
  svg text {{ font-family: 'DejaVu Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif; }}
  .f3-title {{ font-size: 17px; font-weight: bold; fill: {INK}; }}
  .f3-lbl {{ font-size: 17px; font-weight: bold; fill: {INK}; }}
  .f3-h   {{ font-size: 14.5px; font-weight: bold; fill: {INK}; }}
  .f3-cell {{ font-size: 12.6px; font-weight: bold; }}
  .f3-ts  {{ font-size: 12.6px; fill: {MID}; }}
  rect.tile {{ width: 7px; height: 7px; }}
  .f3-card {{ fill: #FFFFFF; stroke: {LIGHT}; stroke-width: 1; }}
</style>
<rect x="0" y="0" width="{W}" height="{height}" fill="#FFFFFF"/>
{joined}
</svg>
'''


def main() -> None:
    path = figure_heldout()
    # Prefer the active environment's converter; never silently skip an export.
    local = Path(sys.executable).parent / "rsvg-convert"
    converter = str(local) if local.exists() else shutil.which("rsvg-convert")
    env = dict(os.environ)
    # cairo stamps every PDF with the wall-clock time, so the export changed bytes on
    # each run while its content did not. pythia.figures drops the date for the same
    # reason; cairo cannot omit it but honors the reproducible-builds convention.
    env.setdefault("SOURCE_DATE_EPOCH", "0")
    # Some Conda environments omit libintl although the parent distribution has it.
    parent_lib = Path(sys.prefix).parent.parent / "lib"
    if sys.platform == "darwin" and (parent_lib / "libintl.8.dylib").exists():
        env["DYLD_FALLBACK_LIBRARY_PATH"] = str(parent_lib) + (
            ":" + env["DYLD_FALLBACK_LIBRARY_PATH"]
            if env.get("DYLD_FALLBACK_LIBRARY_PATH") else "")
    suffixes = (".png",) if os.environ.get("PYTHIA_NO_PDF") == "1" else (".png", ".pdf")
    for suffix in suffixes:
        target = path.with_suffix(suffix)
        if converter:
            options = ["-z", "2.6"] if suffix == ".png" else ["-f", "pdf"]
            command = [converter, *options, str(path), "-o", str(target)]
        else:
            command = ["inkscape", str(path), f"--export-type={suffix[1:]}",
                       "--export-dpi=192", f"--export-filename={target}"]
        subprocess.run(command, check=True, capture_output=True, env=env)
        if not target.exists() or target.stat().st_size == 0:
            raise RuntimeError(f"Missing export: {target}")
        print(f"  rendered {target.name}")

    from PIL import Image, PngImagePlugin
    import hashlib
    png = path.with_suffix(".png")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("SourceSVG_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with Image.open(png) as image:
        image.load()
        image.save(png, pnginfo=metadata)
    # Edit the local manuscript only when explicitly requested.
    if os.environ.get("PYTHIA_EMBED_DOCX") == "1":
        embed_in_docx(png)


def embed_in_docx(png_path: Path) -> None:
    from lxml import etree
    from PIL import Image

    docx_path = ROOT / "publication" / "manuscript.docx"
    if not docx_path.exists():
        return
    placement = json.loads((docx_path.parent / "figure_placement.json").read_text())
    index, = (i for i, figure in enumerate(placement["main"]) if figure["artifact"] == STEM)
    document_path = "word/document.xml"
    ns = {
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    }
    temp_docx = docx_path.with_suffix(".tmp")
    with zipfile.ZipFile(docx_path, "r") as zin:
        doc = etree.fromstring(zin.read(document_path))
        blips = doc.xpath(".//w:body//a:blip[@r:embed]", namespaces=ns)
        if len(blips) != len(placement["main"]):
            raise ValueError("The manuscript figure inventory differs from figure_placement.json")
        blip = blips[index]
        rels = etree.fromstring(zin.read("word/_rels/document.xml.rels"))
        rel_id = blip.get(f"{{{ns['r']}}}embed")
        target, = (rel.get("Target") for rel in rels if rel.get("Id") == rel_id)
        image_path = posixpath.normpath(posixpath.join("word", target))
        drawing, = blip.xpath("ancestor::w:drawing", namespaces=ns)
        extent, = drawing.xpath(".//wp:extent", namespaces=ns)
        with Image.open(png_path) as image:
            height = str(round(int(extent.get("cx")) * image.height / image.width))
        extent.set("cy", height)
        for transform in drawing.xpath(".//a:xfrm/a:ext[@cx]", namespaces=ns):
            transform.set("cy", height)
        replacements = {
            image_path: png_path.read_bytes(),
            document_path: etree.tostring(doc, encoding="UTF-8", xml_declaration=True, standalone=True),
        }
        with zipfile.ZipFile(temp_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                content = replacements.get(item.filename)
                zout.writestr(item, zin.read(item.filename) if content is None else content)
    temp_docx.replace(docx_path)
    print(f"Synchronized {docx_path.relative_to(ROOT)} with Figure {placement['main'][index]['number']}.")


if __name__ == "__main__":
    main()
