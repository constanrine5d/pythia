"""Write a machine-readable reproduction manifest for the current release state."""
from __future__ import annotations

from pathlib import Path
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import sys

from pythia.data import SPLIT_CANDIDATES, SPLIT_SEED
from pythia.grouped_evaluation import ALGORITHM_VERSION, PROTOCOL
from pythia.seeds import MODEL_SEEDS as SEEDS


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "reproduction_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sorted(set(paths))
        if path.is_file()
    }


def main() -> dict:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "biopython",
        "xgboost",
        "lightgbm",
        "catboost",
        "matplotlib",
        "nbformat",
        "nbclient",
        "python-docx",
        "tqdm",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    inputs = [
        ROOT / "environment.yml",
        ROOT / "data" / "metadata.csv",
        ROOT / "data" / "campaign_seeds.json",
        ROOT / "data" / "curation_exclusions.csv",
        ROOT / "data" / "provenance.json",
        ROOT / "results" / "benchmark" / "benchmark_cells.csv",
    ]
    strict = list((ROOT / "results/grouped_evaluation").glob("*.csv")) + list((ROOT / "results/grouped_evaluation").glob("*.json")) + list((ROOT / "results/grouped_evaluation/preds").glob("*.npz")) + list((ROOT / "results/nested/checkpoints").glob("*/*.npy")) + list((ROOT / "results/nested/checkpoints").glob("*/state.json"))
    deliverables = (
        list((ROOT / "models").glob("*"))
        + [ROOT / "graphical_abstract.png"]
        + list((ROOT / "notebooks").glob("*.ipynb"))
        + [
            ROOT / "results" / "reproducibility.csv",
            ROOT / "results" / "health_report.json",
            ROOT / "results" / "numerical_reproduction_checks.json",
        ]
        + list((ROOT / "results" / "exploratory").glob("*.csv"))
        + list((ROOT / "results" / "pet_docking").glob("*"))
        + list((ROOT / "data/docking").glob("*"))
    )
    manifest = {
        "framework": "Pythia",
        "release_identity": "sequence-only CBM-polymer prioritization framework",
        "scope": "Current saved artifacts and their source hashes; generating this manifest does not rerun model fitting or certify full notebook execution.",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "package_versions": versions,
        "fixed_randomness": {
            "fold_partition_seed": SPLIT_SEED,
            "fold_partition_candidates": SPLIT_CANDIDATES,
            "model_seeds": SEEDS,
            "grouped_evaluation_algorithm_version": ALGORITHM_VERSION,
            "protocol": PROTOCOL,
            "cell_interval_draws": 4000,
            "cell_interval_seed": 7,

        },
        "input_hashes": _hashes(inputs),
        "grouped_evaluation_hashes": _hashes(strict),
        "deliverable_hashes": _hashes(deliverables),
        "notes": [
            "Prediction caches are included as sources; execution logs are "
            "excluded from this hash list.",
            "Platform and package versions describe the environment that wrote this "
            "manifest; fixed numerical seeds are listed separately.",
            "The notebooks regenerate figures, dataset tables and campaign results.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"Wrote {OUTPUT.relative_to(ROOT)} with "
        f"{len(manifest['deliverable_hashes'])} deliverable hashes."
    )
    return manifest


if __name__ == "__main__":
    main()
