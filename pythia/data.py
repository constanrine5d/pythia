"""Generate Pythia's analytical data tables.

The released ``data/metadata.csv`` is the curated analytical dataset.  This module
recreates every table derived from it:

* binary assay labels and per-polymer counts;
* MMseqs2 sequence groups;
* the deterministic five-fold, fold assignment balanced across polymers;
* the random-fold comparator used only for the homology audit.

Dataset curation retains 720 of 729 assayed entries, excluding two
non-CBMs and seven tandem constructs; see ``data/provenance.json``.
No machine-specific PDB path is required by the current sequence-only pipeline.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Keep this order: it is part of the deterministic fold-generation procedure.
POLYMERS = ["avicel", "chitin", "starch", "pet", "ldpe", "ps"]
MISSING_LABELS = {
    "BD", "BAD", "BAD_DATA", "NA", "N/A", "NAN", "NONE", "NULL", "", "-", "–",
}
NEGATIVE_LABELS = {"NB", "NON_BINDING", "NO_BINDING", "NONBINDING"}
from pythia.seeds import SPLIT_SEED  # noqa: F401  (env-overridable)
N_FOLDS = 5
SPLIT_CANDIDATES = 512
MMSEQS_ARGUMENTS = [
    "--min-seq-id", "0.5", "-c", "0.8", "--cov-mode", "0",
    "--cluster-mode", "2", "--threads", "1",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def binary_label(value: object) -> float:
    """Map the source assay convention to 1 (binding), 0 (non-binding), or NaN.

    Any numeric result denotes detected binding. ``NB`` denotes no binding. ``BD``
    and the other explicit bad/missing-data codes are excluded for that polymer.
    Unknown text is an error rather than an implicit class assignment.
    """
    text = str(value).strip().upper()
    if text in MISSING_LABELS:
        return np.nan
    if text in NEGATIVE_LABELS:
        return 0.0
    try:
        number = float(text)
    except ValueError as error:
        raise ValueError(f"Unrecognized assay value: {value!r}") from error
    if not np.isfinite(number):
        return np.nan
    return 1.0


def load_metadata(path: Path = DATA / "metadata.csv") -> pd.DataFrame:
    metadata = pd.read_csv(path, dtype={"protein_id": str})
    required = {
        "protein_id", "accession_id", "organism", "cbm_family", "sequence",
        *(f"binding_{polymer}" for polymer in POLYMERS),
    }
    missing = sorted(required.difference(metadata.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    if metadata.protein_id.isna().any() or not metadata.protein_id.is_unique:
        raise ValueError("protein_id must be complete and unique")
    if metadata.sequence.isna().any():
        raise ValueError("sequence must be complete")
    invalid = metadata.sequence.str.upper().str.findall(r"[^ACDEFGHIKLMNPQRSTVWY]")
    bad = metadata.loc[invalid.str.len() > 0, "protein_id"].tolist()
    if bad:
        raise ValueError(f"non-canonical residues in: {', '.join(bad[:10])}")
    for polymer in POLYMERS:
        metadata[f"{polymer}_label"] = metadata[f"binding_{polymer}"].map(binary_label)
    return metadata


def summary_tables(metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    assay = pd.DataFrame([
        {
            "polymer": polymer.upper(),
            "eligible": int(metadata[f"{polymer}_label"].notna().sum()),
            "binding": int((metadata[f"{polymer}_label"] == 1).sum()),
            "non_binding": int((metadata[f"{polymer}_label"] == 0).sum()),
            "excluded_bad_data": int(metadata[f"{polymer}_label"].isna().sum()),
        }
        for polymer in POLYMERS
    ])
    dataset = pd.DataFrame([{
        "proteins": len(metadata),
        "organisms": metadata.organism.nunique(),
        "families": metadata.cbm_family.nunique(),
        "median_length": float(metadata.sequence.str.len().median()),
        "minimum_length": int(metadata.sequence.str.len().min()),
        "maximum_length": int(metadata.sequence.str.len().max()),
    }])
    return assay, dataset


def run_mmseqs(metadata: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Recluster the released sequences with the exact recorded MMseqs2 command."""
    executable = shutil.which("mmseqs")
    if executable is None:
        raise RuntimeError("MMseqs2 is unavailable; install environment.yml first")
    version = subprocess.run(
        [executable, "version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if not version.startswith(("18-8cc5c", "8cc5c")):
        raise RuntimeError(f"MMseqs2 18-8cc5c is required to reproduce the published groups (found {version}).")
    with TemporaryDirectory(dir=ROOT, prefix=".pythia_mmseqs_") as temporary:
        temporary = Path(temporary)
        fasta = temporary / "cbms.fasta"
        with fasta.open("w") as handle:
            for row in metadata.itertuples(index=False):
                handle.write(f">{row.protein_id}\n{row.sequence}\n")
        prefix, work = temporary / "clusters", temporary / "work"
        command = [
            executable, "easy-cluster", str(fasta), str(prefix), str(work),
            *MMSEQS_ARGUMENTS,
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        groups = pd.read_csv(
            str(prefix) + "_cluster.tsv",
            sep="\t",
            names=["group_id", "protein_id"],
            dtype=str,
        )
    groups = groups.sort_values("protein_id").reset_index(drop=True)
    if len(groups) != len(metadata) or not groups.protein_id.is_unique:
        raise RuntimeError("MMseqs2 output does not contain one row per protein")
    record = {
        "mmseqs_version": version,
        "command": "mmseqs easy-cluster cbms.fasta clusters work "
                   + " ".join(MMSEQS_ARGUMENTS),
        "minimum_sequence_identity": 0.5,
        "coverage": 0.8,
        "coverage_mode": 0,
        "cluster_mode": 2,
        "threads": 1,
        "groups": int(groups.group_id.nunique()),
    }
    return groups, record


def build_folds(
    metadata: pd.DataFrame, groups: pd.DataFrame, *, split_seed: int = SPLIT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recreate the fixed grouped and random comparison folds."""
    if set(metadata.protein_id) != set(groups.protein_id):
        raise ValueError("metadata and sequence groups contain different protein IDs")
    frame = metadata.merge(groups, on="protein_id", validate="one_to_one")
    dimensions = ["all_proteins"] + [
        f"{polymer}_{label}"
        for polymer in POLYMERS
        for label in ("non_binding", "binding")
    ]
    group_ids = sorted(frame.group_id.unique())
    features = np.zeros((len(group_ids), len(dimensions)), dtype=np.float64)
    for group_index, group_id in enumerate(group_ids):
        members = frame[frame.group_id == group_id]
        features[group_index, 0] = len(members)
        dimension = 1
        for polymer in POLYMERS:
            labels = members[f"{polymer}_label"]
            features[group_index, dimension] = (labels == 0).sum()
            features[group_index, dimension + 1] = (labels == 1).sum()
            dimension += 2

    target = features.sum(axis=0) / N_FOLDS
    scaled = features / np.maximum(target, 1)
    best: tuple[tuple[float, float, int], np.ndarray] | None = None
    denominator = np.maximum(target, 1)
    candidate_folds = np.arange(N_FOLDS)
    for candidate_index in range(SPLIT_CANDIDATES):
        generator = np.random.default_rng(split_seed + candidate_index)
        difficulty = (
            scaled.max(axis=1)
            + 0.15 * scaled.sum(axis=1)
            + generator.uniform(0, 1e-6, len(group_ids))
        )
        order = np.argsort(-difficulty, kind="stable")
        assignment = np.full(len(group_ids), -1, dtype=int)
        counts = np.zeros((N_FOLDS, len(dimensions)), dtype=np.float64)
        for group_index in order:
            trial = np.repeat(counts[None, :, :], N_FOLDS, axis=0)
            trial[candidate_folds, candidate_folds] += features[group_index]
            relative = (trial - target) / denominator
            mean_square = np.square(relative).mean(axis=(1, 2))
            maximum = np.maximum(relative, 0).max(axis=(1, 2))
            tie_breaker = generator.random(N_FOLDS)
            selected = min(range(N_FOLDS), key=lambda fold: (
                mean_square[fold], maximum[fold], counts[fold, 0], tie_breaker[fold],
            ))
            assignment[group_index] = selected
            counts[selected] += features[group_index]
        relative = (counts - target) / np.maximum(target, 1)
        score = (
            float(np.abs(relative).max()),
            float(np.sqrt(np.square(relative).mean())),
            candidate_index,
        )
        if best is None or score < best[0]:
            best = score, assignment.copy()
    assert best is not None
    score, assignment = best
    group_to_fold = dict(zip(group_ids, assignment))

    records = []
    for polymer in POLYMERS:
        label_column = f"{polymer}_label"
        polymer_rows = frame.loc[
            frame[label_column].notna(), ["protein_id", "group_id", label_column]
        ].copy()
        polymer_rows = polymer_rows.rename(columns={label_column: "label"}).reset_index(drop=True)
        polymer_rows["sequence_fold"] = polymer_rows.group_id.map(group_to_fold).astype(int)
        polymer_rows["random_fold"] = -1
        splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=split_seed)
        for fold, (_, test_index) in enumerate(splitter.split(polymer_rows, polymer_rows.label)):
            polymer_rows.loc[test_index, "random_fold"] = fold
        polymer_rows.insert(0, "polymer", polymer)
        records.append(polymer_rows)
    outer = pd.concat(records, ignore_index=True)
    if outer.groupby("protein_id").sequence_fold.nunique().max() != 1:
        raise AssertionError("a protein was assigned to different grouped folds")
    for fold in range(N_FOLDS):
        train = set(outer.loc[outer.sequence_fold != fold, "group_id"])
        test = set(outer.loc[outer.sequence_fold == fold, "group_id"])
        if not train.isdisjoint(test):
            raise AssertionError(f"sequence-group leakage in fold {fold}")

    search = pd.DataFrame([{
        "algorithm": "seeded_multi_endpoint_greedy_v1",
        "split_seed": split_seed,
        "candidate_splits": SPLIT_CANDIDATES,
        "selected_candidate_index": score[2],
        "balance_dimensions": len(dimensions),
        "maximum_relative_count_deviation": score[0],
        "rms_relative_count_deviation": score[1],
    }])
    fold_summary = (
        outer.groupby(["polymer", "sequence_fold", "label"]).size()
        .unstack(fill_value=0)
        .rename(columns={0.0: "non_binding", 1.0: "binding"})
        .rename_axis(columns=None)
        .reset_index()
    )
    return outer, search, fold_summary


def prepare_dataset(out: Path):
    """Derive assay summaries, homology clusters and the shared folds."""
    metadata = load_metadata()
    assay, dataset = summary_tables(metadata)
    groups, clustering = run_mmseqs(metadata)
    outer, search, folds = build_folds(metadata, groups)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "assay_summary": assay,
        "dataset_summary": dataset,
        "sequence_groups": groups,
        "outer_folds": outer,
        "outer_fold_balance_search": search,
        "outer_fold_summary": folds,
    }.items():
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "sequence_clustering.json").write_text(json.dumps(clustering, indent=2) + "\n")
    return assay, dataset, outer
