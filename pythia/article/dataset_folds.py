"""Compose the publication dataset figure from the two saved vector diagrams."""
import os
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
INPUT = Path(os.environ.get("PYTHIA_FIGURE_OUT", ROOT / "publication/figures"))
OUTPUT = Path(os.environ.get("PYTHIA_PANEL_OUT", INPUT))
SVG = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", SVG[1:-1])
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def build():
    chart = ET.parse(INPUT / "figure2_dataset.svg").getroot()
    fold = ET.parse(INPUT / "grouped_fold_schematic.svg").getroot()
    _, _, width, height = map(float, chart.get("viewBox").split())
    # The five fold boxes occupy x=36.75 to 723.25 in the fold schematic.
    scale = (width - 16) / 686.5
    bottom = height - 13 + scale * 255
    chart.set("height", f"{bottom}pt")
    chart.set("viewBox", f"0 0 {width} {bottom}")
    panel = ET.SubElement(chart, SVG + "g", {
        "id": "fold-assignment",
        "transform": f"translate(8 {height-13}) scale({scale}) translate(-36.75 0)",
        "font-family": "DejaVu Sans, sans-serif",
    })
    started = False
    for node in fold:
        if node.get("class") == "f3-lbl":
            if started:
                break
            started = True
            node.text = "c"
            node.set("x", "30")
            node.set("y", "24")
        if not started:
            continue
        if node.tag == SVG + "text":
            cls = node.get("class")
            node.set("style", "fill:#000000")
            node.set("font-size", {"f3-lbl": "13", "f3-h": "14.5", "f3-ts": "12.6"}[cls])
            if cls in ("f3-lbl", "f3-h"):
                node.set("font-weight", "bold")
        for tile in node.iter(SVG + "rect"):
            if tile.get("class") == "tile":
                tile.set("width", "7")
                tile.set("height", "7")
        panel.append(node)
    assert sum(t.get("class") == "tile" for t in panel.iter()) == 720
    out = OUTPUT / "figure2_dataset_folds.svg"
    ET.ElementTree(chart).write(out, encoding="utf-8", xml_declaration=True)
    for fmt in ("pdf", "png"):
        options = ["--dpi-x", "600", "--dpi-y", "600"] if fmt == "png" else []
        subprocess.run(["rsvg-convert", *options, "--background-color", "white",
                        "-f", fmt, "-o", str(out.with_suffix("." + fmt)), str(out)], check=True)


if __name__ == "__main__":
    build()
