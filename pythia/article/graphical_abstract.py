"""Draw the graphical abstract (5:2 landscape, 10 x 4 in): sequence -> Pythia -> six calls.

Standard library plus Pillow; run with the default interpreter.  Data read:
  models/registry_trained_models.json   released decision thresholds (the ticks on the rings).
Colors are the website/Figure 1 tokens (pythia/article/framework.py); the beads use the Figure 1a
CBM-family colors.  The six example scores repeat the illustrative candidate of Figure 1d (LDPE
added); the bead order is decorative.  The mark is the website logo (website/index.html).
Writes graphical_abstract.{svg,png,pdf,tif} into publication/figures/ (author-side folder);
`PYTHIA_GA_OUT` redirects the output.  All text is 20 units (14.4 pt) at the printed size.
"""
from __future__ import annotations
import json
import math
import os
import random
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("PYTHIA_GA_OUT", ROOT / "publication" / "figures"))

W, H = 1000, 400            # 5:2; 1 unit = 0.01 in, so 20 units = 14.4 pt at 10 x 4 in
BODY = 20.0

# Website / Figure 1 tokens
INK, ACCENT, WASH = "#1B1F30", "#5D69B1", "#EEF0F8"
FAINT, LINE = "#9AA0B4", "#E2E5F0"
BIND_BG, BIND_EDGE, BIND_TXT = "#EDF6EF", "#C5DFCB", "#235B37"
NOBIND_BG, NOBIND_EDGE = "#F1F5F9", "#CBD5E1"
BEADS = ["#0072B2", "#56B4E9", "#E69F00", "#CC79A7"]      # CBM2, CBM3, CBM10, CBM64
FONT = "'Helvetica', Arial, sans-serif"
SERIF = "Georgia, 'Source Serif 4', serif"       # the website wordmark face; Georgia is the fallback
POLYMERS = ["avicel", "chitin", "starch", "pet", "ldpe", "ps"]
LABEL = {"avicel": "Avicel", "chitin": "Chitin", "starch": "Starch",
         "pet": "PET", "ldpe": "LDPE", "ps": "PS"}
SCORE = {"avicel": 0.684, "chitin": 0.66, "ps": 0.59, "pet": 0.22, "starch": 0.31,
         "ldpe": 0.28}                           # illustrative candidate (Figure 1d values)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=BODY, fill=INK, anchor="start", weight="normal", font=FONT):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')


def circle(x, y, r, fill="none", stroke="none", sw=1.0, extra=""):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke != "none" else ""
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{st}{extra}/>'


def line(x1, y1, x2, y2, stroke=INK, sw=2.0, cap="round", marker="", extra=""):
    mk = f' marker-end="url(#{marker})"' if marker else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="{cap}"{mk}{extra}/>')


def inputs():
    reg = json.loads((ROOT / "models" / "registry_trained_models.json").read_text())["models"]
    assert all(reg[k]["threshold_scale"] == "probability" for k in POLYMERS)
    return {k: float(reg[k]["threshold"]) for k in POLYMERS}


FOLD_SEED = 3


def fold_chain(seed, n_fold=21, n_tail=6, r=11.0, step=26.0, xe=250.0, yend=200.0):
    """Bead centers N->C: a compact, self-avoiding folded chain that exits as a straight C-terminal tail."""
    tail = [(xe - step * i, yend) for i in range(n_tail)]          # C-terminus first
    rng = random.Random(seed)
    lo_x, hi_x, lo_y, hi_y = 36.0, 176.0, 86.0, 216.0
    centre = (104.0, 150.0)
    chain = [tail[-1]]
    pts = tail[:]
    heading = math.pi + rng.uniform(-0.8, 0.8)
    for _ in range(n_fold):
        px, py = chain[-1]
        best = None
        for _ in range(48):
            h = heading + rng.uniform(-2.2, 2.2)
            q = (px + step * math.cos(h), py + step * math.sin(h))
            if not (lo_x <= q[0] <= hi_x and lo_y <= q[1] <= hi_y):
                continue
            if any(math.hypot(q[0] - x, q[1] - y) < 2 * r + 2.5 for x, y in pts[:-1] if (x, y) != (px, py)):
                continue
            score = math.hypot(q[0] - centre[0], q[1] - centre[1]) + rng.uniform(0, 34)
            if best is None or score < best[0]:
                best = (score, q, h)
        if best is None:
            return None
        chain.append(best[1])
        pts.append(best[1])
        heading = best[2]
    return chain[::-1] + tail[-2::-1]            # N-terminus ... junction ... straight C-terminal tail


def sequence(seed=None, r=11.0):
    """Folded CBM: a tangled bead chain that leaves at the C-terminus as a straight line (the input)."""
    seed = FOLD_SEED if seed is None else seed
    for attempt in range(seed, seed + 5000):
        beads = fold_chain(attempt)
        if beads:
            break
    else:
        raise RuntimeError("no folded chain found")
    rng = random.Random(9)
    xs = [x for x, _ in beads]
    o = ["<polyline fill=\"none\" stroke=\"" + FAINT + "\" stroke-width=\"4\" stroke-linecap=\"round\" "
         "stroke-linejoin=\"round\" points=\"" + " ".join(f"{x:.1f},{y:.1f}" for x, y in beads) + "\"/>"]
    o += [circle(x, y, r, rng.choice(BEADS), "#FFFFFF", 2.4) for x, y in beads]
    o.append(text((min(xs) - r + max(xs) + r) / 2, 262, "CBM sequence", BODY, INK, "middle"))
    return o


def logo_mark(cx, cy, scale=3.2):
    """The website mark (48 x 48 viewBox): a staircase of rounded squares; ink copies fade out."""
    ox, oy = cx - 24 * scale, cy - 26 * scale

    def sq(x, y, w, fill, op=1.0):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="6" rx="1.6" fill="{fill}"'
                + (f' fill-opacity="{op}"' if op < 1 else "") + "/>")
    parts = [sq(x, 8, 6, "url(#pa)") for x in (6, 14, 22, 30)] + [sq(38, 8, 4, "url(#pa)")]
    parts += [sq(x, 18, 6, INK, .34) for x in (6, 14, 22)]
    parts += [sq(x, 28, 6, INK, .22) for x in (6, 14)]
    parts += [sq(6, 38, 6, INK, .14)]
    return f'<g transform="translate({ox:.1f} {oy:.1f}) scale({scale})">' + "".join(parts) + "</g>"


def model(x0=306, w=240):
    cx, y0, h = x0 + w / 2, 72, 256
    o = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="22" fill="{WASH}"/>']
    o.append(logo_mark(cx, 158, 3.2))
    o.append(text(cx, 284, "Pythia", 58, INK, "middle", "bold", SERIF))
    return o, x0 + w


HELV_BOLD = {"B": 722, "i": 278, "n": 611, "d": 611, "g": 611}


def call_pill(x, cy, w, binds, h=34):
    o = [f'<rect x="{x}" y="{cy - h / 2:.1f}" width="{w}" height="{h}" rx="9" '
         f'fill="{BIND_BG if binds else NOBIND_BG}" stroke="{BIND_EDGE if binds else NOBIND_EDGE}" '
         f'stroke-width="1.8"/>']
    mid = x + w / 2
    if binds:                                          # the website badge: check + "Binding", centered as one group
        tw = sum(HELV_BOLD[c] for c in "Binding") * BODY / 1000
        check_w, gap = 17.0, 8.0
        left = mid - (check_w + gap + tw) / 2
        cx0 = left + 1.3                               # the stroke caps add 1.3 on each side
        o.append(f'<path d="M {cx0:.1f} {cy + 1:.1f} L {cx0 + 5:.1f} {cy + 7:.1f} L {cx0 + 14.4:.1f} '
                 f'{cy - 6:.1f}" fill="none" stroke="{BIND_TXT}" stroke-width="2.6" '
                 f'stroke-linecap="round" stroke-linejoin="round"/>')
        o.append(text(left + check_w + gap, cy + 7, "Binding", BODY, BIND_TXT, "start", "bold"))
    else:
        o.append(text(mid, cy + 7, "Non-binding", BODY, INK, "middle", "bold"))
    return o


def calls(src_x, thr, px=692, top=52, step=56, src_y=200):
    o = []
    r, sw = 18, 6
    circ = 2 * math.pi * r
    for i, key in enumerate(POLYMERS):
        py = top + i * step + (14 if i >= 3 else 0)
        binds = SCORE[key] > thr[key]
        o.append(f'<path d="M{src_x + 2:.1f},{src_y} C{src_x + 50:.1f},{src_y} {px - 76:.1f},{py:.1f} '
                 f'{px - r - 8:.1f},{py:.1f}" fill="none" stroke="{FAINT}" stroke-width="2.2" '
                 f'stroke-linecap="round"/>')
        o.append(circle(px, py, r, "#FFFFFF", LINE, sw))
        o.append(circle(px, py, r, "none", ACCENT, sw,
                        f' stroke-dasharray="{circ * SCORE[key]:.1f} {circ:.1f}" stroke-linecap="butt" '
                        f'transform="rotate(-90 {px} {py:.1f})"'))
        a = 2 * math.pi * thr[key]                   # threshold tick, clockwise from 12 o'clock
        s, c = math.sin(a), -math.cos(a)
        o.append(line(px + (r - 5) * s, py + (r - 5) * c, px + (r + 5) * s, py + (r + 5) * c,
                      INK, 2.0, cap="butt", extra=' stroke-opacity="0.45"'))
        o.append(text(px + r + 14, py + 7, LABEL[key], BODY, INK))
        o += call_pill(820, py, 152, binds)
    return o


def build():
    thr = inputs()
    m, mx = model()
    b = sequence() + m + calls(mx, thr)
    b.append(line(268, 200, 298, 200, INK, 2.8, marker="tip"))
    defs = ('<defs><linearGradient id="pa" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="{ACCENT}"/><stop offset="100%" stop-color="#8B95D1"/>'
            '</linearGradient>'
            '<marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" '
            f'markerHeight="5" orient="auto"><path d="M1 1 L9 5 L1 9" fill="none" stroke="{INK}" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="10in" height="4in" '
            f'viewBox="0 0 {W} {H}">\n{defs}\n<rect width="{W}" height="{H}" fill="#FFFFFF"/>\n'
            + "\n".join(b) + "\n</svg>\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    svg = OUT / "graphical_abstract.svg"
    svg.write_text(build(), encoding="utf-8")
    conv = shutil.which("rsvg-convert")
    assert conv, "rsvg-convert is required"
    env = dict(os.environ, SOURCE_DATE_EPOCH="0")
    png, pdf, tif = (OUT / f"graphical_abstract.{e}" for e in ("png", "pdf", "tif"))
    subprocess.run([conv, "-d", "600", "-p", "600", str(svg), "-o", str(png)], check=True, env=env)
    subprocess.run([conv, "-f", "pdf", str(svg), "-o", str(pdf)], check=True, env=env)
    from PIL import Image
    with Image.open(png) as im:
        im.convert("RGB").save(tif, compression="tiff_lzw", dpi=(600, 600))
        print(f"{png.name}: {im.size[0]} x {im.size[1]} px")
    print("wrote", svg, pdf, tif)


if __name__ == "__main__":
    main()
