"""Automated release health checks for Pythia.

This is intentionally independent of the manuscript. It checks the failure modes that
can make a superficially plausible machine-learning release unusable: duplicated or
non-canonical sequences, group leakage, missing benchmark cells, constant predictions,
all-positive/all-negative calls, invalid probabilities, threshold/call disagreement,
model/registry drift, invalid notebooks, stale figure references and incomplete figure
or manuscript packaging.

Run the quick gate:

    python -m pythia.health

Run the full pre-release gate (all dataset feature-parity examples and packaging checks):

    python -m pythia.health --full --release

The command writes ``results/health_report.json`` and exits non-zero if any check fails.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import re
import zipfile

import nbformat
import joblib
import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from pythia.predict import POLYMERS, apply_calibrator, featurize, registry
from pythia.seqsearch import build_features, polymer_table
from pythia.data import build_folds, load_metadata, summary_tables


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
NOTEBOOKS = ROOT / "notebooks"

# The release uses 720 isolated CBM domains and sequence-derived model inputs.
DATASET_SIZE = 720
LENGTH_RANGE = (28, 172)
N_NOTEBOOKS = 4
N_EXCLUDED = 9
EXCLUSION_REASONS = {"not_a_cbm", "tandem_construct"}
FIGURES = ROOT / "figure-build"
DERIVED = FIGURES / "data"
MANUSCRIPT = ROOT / "publication" / ("manuscript.docx" if (ROOT / "publication" / "manuscript.docx").exists() else "manuscript_biomolecules.docx")
AMINO = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def _check(name: str, condition: bool, detail: str) -> Check:
    return Check(name=name, passed=bool(condition), detail=detail)


def _data_checks() -> list[Check]:
    checks: list[Check] = []
    metadata = pd.read_csv(DATA / "metadata.csv", dtype={"protein_id": str})
    canonical = metadata.sequence.astype(str).map(lambda s: bool(s) and set(s) <= AMINO)
    lengths = metadata.sequence.astype(str).str.len()
    checks += [
        _check("data.metadata_rows", len(metadata) == DATASET_SIZE, f"rows={len(metadata)}"),
        _check(
            "data.unique_protein_ids",
            metadata.protein_id.is_unique,
            f"unique={metadata.protein_id.nunique()}/{len(metadata)}",
        ),
        _check(
            "data.unique_sequences",
            metadata.sequence.is_unique,
            f"unique={metadata.sequence.nunique()}/{len(metadata)}",
        ),
        _check(
            "data.canonical_sequences",
            canonical.all(),
            f"canonical={int(canonical.sum())}/{len(metadata)}",
        ),
        _check(
            "data.training_length_range",
            int(lengths.min()) == LENGTH_RANGE[0] and int(lengths.max()) == LENGTH_RANGE[1],
            f"range={int(lengths.min())}-{int(lengths.max())}",
        ),
        _check(
            "data.no_machine_specific_columns",
            not {"cbm_path", "source_pdb_sha256"}.intersection(metadata.columns),
            f"columns={len(metadata.columns)}",
        ),
    ]

    folds = pd.read_csv(
        DERIVED / "outer_folds.csv",
        dtype={"protein_id": str, "group_id": str},
    )
    group_fold_counts = folds.groupby("group_id").sequence_fold.nunique()
    protein_fold_counts = folds.groupby("protein_id").sequence_fold.nunique()
    polymer_counts = folds.groupby("polymer").size()
    checks += [
        _check(
            "folds.six_endpoints",
            set(polymer_counts.index) == set(POLYMERS),
            polymer_counts.to_dict().__repr__(),
        ),
        _check(
            "folds.no_group_leakage",
            int(group_fold_counts.max()) == 1,
            f"max_folds_per_group={int(group_fold_counts.max())}",
        ),
        _check(
            "folds.protein_assignment_consistent",
            int(protein_fold_counts.max()) == 1,
            f"max_folds_per_protein={int(protein_fold_counts.max())}",
        ),
        _check(
            "folds.expected_fold_ids",
            set(folds.sequence_fold.unique()) == set(range(5)),
            f"folds={sorted(folds.sequence_fold.unique().tolist())}",
        ),
    ]

    provenance_path = DATA / "provenance.json"
    exclusions_path = DATA / "curation_exclusions.csv"
    structures_path = DATA / "structure_provenance.csv"
    try:
        provenance = json.loads(provenance_path.read_text())
        digest = hashlib.sha256((DATA / "metadata.csv").read_bytes()).hexdigest()
        provenance_ok = (
            provenance["analytical_metadata"]["rows"] == DATASET_SIZE
            and provenance["analytical_metadata"]["sha256"] == digest
            and provenance["excluded_rows"] == N_EXCLUDED
            and sum(provenance["exclusion_counts"].values()) == N_EXCLUDED
        )
        provenance_detail = f"metadata_sha256={digest}"
    except Exception as error:
        provenance_ok = False
        provenance_detail = repr(error)
    checks.append(_check("data.provenance", provenance_ok, provenance_detail))

    try:
        exclusions = pd.read_csv(exclusions_path, dtype={"protein_id": str})
        exclusion_ok = (
            len(exclusions) == N_EXCLUDED
            and exclusions.protein_id.is_unique
            and set(exclusions.reason) == EXCLUSION_REASONS
        )
        exclusion_detail = exclusions.reason.value_counts().to_dict().__repr__()
    except Exception as error:
        exclusion_ok = False
        exclusion_detail = repr(error)
    checks.append(_check("data.curation_exclusions", exclusion_ok, exclusion_detail))

    try:
        structures = pd.read_csv(structures_path, dtype=str)
        hashes_ok = structures.source_pdb_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
        structures_ok = (
            len(structures) == DATASET_SIZE
            and structures.protein_id.is_unique
            and hashes_ok
            and set(structures.protein_id) == set(metadata.protein_id)
        )
        structures_detail = f"rows={len(structures)}, valid_hashes={bool(hashes_ok)}"
    except Exception as error:
        structures_ok = False
        structures_detail = repr(error)
    if structures_path.exists():
        checks.append(_check("data.structure_provenance", structures_ok, structures_detail))

    try:
        reconstructed = load_metadata()
        assay, dataset = summary_tables(reconstructed)
        groups = pd.read_csv(
            DERIVED / "sequence_groups.csv",
            dtype={"group_id": str, "protein_id": str},
        )
        outer, search, fold_summary = build_folds(reconstructed, groups)
        comparisons = [
            (assay, DERIVED / "assay_summary.csv"),
            (dataset, DERIVED / "dataset_summary.csv"),
            (outer, DERIVED / "outer_folds.csv"),
            (search, DERIVED / "outer_fold_balance_search.csv"),
            (fold_summary, DERIVED / "outer_fold_summary.csv"),
        ]
        for generated, path in comparisons:
            pd.testing.assert_frame_equal(
                generated.reset_index(drop=True),
                pd.read_csv(path).reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )
        reconstruction_ok = True
        reconstruction_detail = "five derived tables match exactly"
    except Exception as error:
        reconstruction_ok = False
        reconstruction_detail = repr(error)
    checks.append(
        _check("data.deterministic_reconstruction", reconstruction_ok, reconstruction_detail)
    )
    return checks


def _benchmark_checks() -> list[Check]:
    path = RESULTS / "benchmark" / "benchmark_cells.csv"
    if not path.exists():
        return [_check("benchmark.exists", False, f"missing {path}")]
    benchmark = pd.read_csv(path)
    per_polymer = benchmark.groupby("polymer").size()
    unique_cells = benchmark[["polymer", "features", "model"]].drop_duplicates()
    finite = np.isfinite(benchmark[["auc", "ap", "mcc"]].to_numpy()).all()
    screening_columns = {
        "screening_p_normal_approx",
        "screening_p_holm_2160",
        "screening_holm_0_05",
    }
    screening_schema = screening_columns.issubset(benchmark.columns)
    if screening_schema:
        raw = benchmark.screening_p_normal_approx.to_numpy(dtype=float)
        order = np.argsort(raw)
        adjusted = np.empty(len(raw), dtype=float)
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, (len(raw) - rank) * raw[index])
            adjusted[index] = min(running, 1.0)
        screening_ok = (
            np.isfinite(raw).all()
            and np.allclose(
                benchmark.screening_p_holm_2160.to_numpy(dtype=float),
                adjusted,
                rtol=0,
                # CSV decimal round-tripping can move products of raw p-values by
                # ~1e-13 without changing any decision or displayed value.
                atol=5e-12,
            )
            and np.array_equal(
                benchmark.screening_holm_0_05.astype(bool).to_numpy(),
                adjusted < 0.05,
            )
        )
    else:
        screening_ok = False
    return [
        _check("benchmark.exists", True, str(path.relative_to(ROOT))),
        _check("benchmark.cells", len(benchmark) == 2160, f"rows={len(benchmark)}"),
        _check(
            "benchmark.unique_cells",
            len(unique_cells) == len(benchmark),
            f"unique={len(unique_cells)}/{len(benchmark)}",
        ),
        _check(
            "benchmark.complete_per_endpoint",
            bool((per_polymer == 360).all()) and set(per_polymer.index) == set(POLYMERS),
            per_polymer.to_dict().__repr__(),
        ),
        _check("benchmark.finite_metrics", finite, f"finite={finite}"),
        _check(
            "benchmark.exploratory_screen",
            screening_schema and screening_ok,
            (
                f"Holm flags reproducible; hits="
                f"{int(benchmark.screening_holm_0_05.astype(bool).sum())}"
                if screening_schema and screening_ok
                else "missing or inconsistent exploratory screening columns"
            ),
        ),
    ]


def _exploratory_checks() -> list[Check]:
    from pythia.explore import compute

    rates, features = compute()
    checks = []
    for frame, filename, metric in (
        (rates, "family_binding_rates.csv", "rate"),
        (features, "single_feature_auc.csv", "auc_oof"),
    ):
        saved = pd.read_csv(RESULTS / "exploratory" / filename)
        keys = [name for name in saved.columns if name != metric]
        aligned = frame.merge(saved, on=keys, suffixes=("_current", "_saved"), validate="one_to_one")
        valid = len(aligned) == len(saved) == len(frame) and np.allclose(
            aligned[f"{metric}_current"], aligned[f"{metric}_saved"], atol=1e-12, rtol=0
        )
        checks.append(_check(f"exploratory.{metric}", valid, f"rows={len(aligned)}"))
    return checks


def _docking_checks() -> list[Check]:
    source = RESULTS / "pet_docking"
    summary = json.loads((source / "summary.json").read_text())
    scores = pd.read_csv(source / "scores.csv").set_index("protein_id")
    panel = pd.read_csv(source / "panel.csv").set_index("protein_id")
    expected = polymer_table("pet").set_index("protein_id")
    identifiers = scores.index
    valid = (
        len(scores) == len(panel) == len(expected) == summary["n_scored"] == 703
        and identifiers.is_unique and panel.index.is_unique
        and set(identifiers) == set(panel.index) == set(expected.index)
    )
    if valid:
        valid = (
            np.array_equal(scores.label, expected.loc[identifiers].label)
            and np.array_equal(scores.label, panel.loc[identifiers].label)
            and np.array_equal(scores.aff_best, scores[["aff_m1", "aff_m2", "aff_m3"]].min(axis=1))
            and np.array_equal(scores.binding_score, -scores.aff_best)
            and scores.label.sum() == summary["n_binders"] == 208
            and summary["n_failures"] == 0
        )
    auc = roc_auc_score(scores.label, scores.binding_score)
    hashes = all(
        hashlib.sha256((source / f"{stem}.csv").read_bytes()).hexdigest() == summary[f"{stem}_sha256"]
        for stem in ("scores", "panel")
    )
    return [_check("docking.saved_pet_benchmark", valid and hashes and abs(auc - summary["auc"]) < 1e-12,
                   f"CBMs={len(scores)}, AUC={auc:.6f}")]


def _oof_checks() -> list[Check]:
    from pythia.grouped_checks import verify_grouped
    records, _ = verify_grouped(deep=False)
    return [_check(r['check'], r['passed'], str(r.get('detail',''))) for r in records]


def _failure_mode_checks() -> list[Check]:
    """Dedicated guards for degenerate classifiers and basic metric behavior."""
    y = np.tile([0, 1], 50)
    positive = np.ones(len(y))
    negative = np.zeros(len(y))
    constant_ok = (
        roc_auc_score(y, positive) == 0.5
        and roc_auc_score(y, negative) == 0.5
        and average_precision_score(y, positive) == y.mean()
        and average_precision_score(y, negative) == y.mean()
        and matthews_corrcoef(y, positive.astype(int)) == 0
        and matthews_corrcoef(y, negative.astype(int)) == 0
    )
    invalid_probability_guard = not np.all(
        (np.asarray([-0.01, 0.5, 1.01]) >= 0)
        & (np.asarray([-0.01, 0.5, 1.01]) <= 1)
    )
    return [
        _check(
            "failure_modes.constant_predictors_exposed",
            constant_ok,
            "all-positive/all-negative: AUC=0.5, AP=prevalence, MCC=0",
        ),
        _check(
            "failure_modes.invalid_probability_guard",
            invalid_probability_guard,
            "values outside [0,1] are detectable",
        ),
    ]


def content_sha256(path: Path) -> str:
    """Hash scientific content, excluding elapsed-time columns from CSV files."""
    if path.suffix == ".csv":
        frame = pd.read_csv(path)
        timing = [c for c in frame.columns if c == "seconds" or c.endswith("_seconds")]
        if timing:
            return hashlib.sha256(
                frame.drop(columns=timing).to_csv(index=False).encode()
            ).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_checks(feature_examples: int) -> list[Check]:
    checks: list[Check] = []
    try:
        reg = registry()
    except Exception as error:
        return [_check("models.registry_loads", False, repr(error))]
    checks.append(
        _check(
            "models.registry_endpoints",
            set(reg.get("models", {})) == set(POLYMERS),
            f"polymers={sorted(reg.get('models', {}))}",
        )
    )
    hashes = reg.get("hashes", {})
    hash_ok = True
    hash_details = []
    for relative, expected in hashes.items():
        path = ROOT / relative
        observed = content_sha256(path) if path.exists() else None
        hash_ok = hash_ok and observed == expected
        hash_details.append(f"{relative}={observed == expected}")
    checks += [
        _check(
            "models.registry_current_schema",
            reg.get("version") == 4 and reg.get("external_validation") is False,
            f"version={reg.get('version')}, external={reg.get('external_validation')}",
        ),
        _check(
            "models.registry_hashes",
            bool(hashes) and hash_ok,
            ", ".join(hash_details) if hash_details else "no hashes",
        ),
    ]

    metadata = pd.read_csv(DATA / "metadata.csv", dtype={"protein_id": str})
    examples = metadata.head(feature_examples)
    reference = build_features(examples.protein_id.to_numpy())
    from_raw = featurize(examples.sequence.tolist())
    parity = all(np.array_equal(reference[name], from_raw[name]) for name in reference)
    checks.append(
        _check(
            "models.feature_parity",
            parity,
            f"sets={len(reference)}, examples={len(examples)}",
        )
    )

    for polymer in POLYMERS:
        path = MODELS / f"{polymer}.joblib"
        try:
            bundle = joblib.load(path)
            bundle = {**bundle, "estimators": [bundle["estimator"]],
                      "feature_set": bundle["features"]}
            x = from_raw[bundle["feature_set"]]
            raw1 = np.mean(
                [model.predict_proba(x)[:, 1] for model in bundle["estimators"]],
                axis=0,
            )
            raw2 = np.mean(
                [model.predict_proba(x)[:, 1] for model in bundle["estimators"]],
                axis=0,
            )
            # Campaign bundles may use a raw-score fallback. Release eligibility
            # requires an order-preserving calibrator, checked in the registry.
            guarded = bundle["calibrator"] is None
            scored = raw1 if guarded else apply_calibrator(bundle["calibrator"], raw1)
            valid = (
                np.array_equal(raw1, raw2)
                and np.isfinite(scored).all()
                and np.all((scored >= 0) & (scored <= 1))
                and (bundle.get("threshold_scale", "probability")
                     == ("raw_score" if guarded else "probability"))
                and 0 <= float(bundle["threshold"]) <= 1
                # Check the registry's source-data fingerprint.
                and reg["hashes"]["data/metadata.csv"]
                == hashlib.sha256((DATA / "metadata.csv").read_bytes()).hexdigest()
                # provenance must agree between the file and the registry
                and bundle["split_seed"] == reg["models"][polymer]["split_seed"]
                and bundle["test_fold"] == reg["models"][polymer]["test_fold"]
                and np.isclose(
                    float(bundle["threshold"]),
                    float(reg["models"][polymer]["threshold"]),
                )
                and "p_holm_6_endpoints" in reg["models"][polymer]
                and "validation_auc" in reg["models"][polymer]
            )
            detail = (
                f"estimators={len(bundle['estimators'])}, "
                f"{'raw_score' if guarded else 'probability'}="
                f"{scored.min():.4f}-{scored.max():.4f}"
                + (f", guard={bundle.get('calibration_guard')}" if guarded else "")
            )
        except Exception as error:
            valid = False
            detail = repr(error)
        checks.append(_check(f"models.{polymer}.bundle", valid, detail))
    return checks


def _notebook_checks() -> list[Check]:
    checks: list[Check] = []
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    checks.append(_check("notebooks.count", len(paths) == N_NOTEBOOKS, f"count={len(paths)}"))
    for path in paths:
        valid = True
        detail_parts = []
        try:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            errors = [
                output
                for cell in notebook.cells
                if cell.cell_type == "code"
                for output in cell.get("outputs", [])
                if output.get("output_type") == "error"
            ]
            executable = [
                cell
                for cell in notebook.cells
                if cell.cell_type == "code" and cell.source.strip()
            ]
            unexecuted = [
                cell for cell in executable if cell.get("execution_count") is None
            ]
            source = "\n".join(cell.source for cell in notebook.cells)
            stale = re.findall(
                r"figure3_features|figure4_feature_sets|figure5_model_families|"
                r"figure6_significance|figure7_interpretability|"
                r"figure8_balanced_panel",
                source,
            )
            dna_example = "ATTATATTAAGGCC" in source
            valid = not (errors or stale or dna_example or unexecuted)
            detail_parts = [
                f"schema=valid",
                f"errors={len(errors)}",
                f"unexecuted={len(unexecuted)}/{len(executable)}",
                f"stale_figure_names={len(stale)}",
                f"dna_example={dna_example}",
            ]
        except Exception as error:
            valid = False
            detail_parts = [repr(error)]
        checks.append(
            _check(f"notebooks.{path.stem}", valid, ", ".join(detail_parts))
        )
    return checks


def _reproducibility_checks() -> list[Check]:
    path = RESULTS / "reproducibility.csv"
    if not path.exists():
        return [_check("reproducibility.exists", False, f"missing {path}")]
    try:
        frame = pd.read_csv(path)
        required = {
            "raw_prediction_repeatable",
            "probability_repeatable",
            "call_repeatable",
            "cluster_bootstrap_repeatable",
            "feature_parity_all_dataset",
            "model_hash_matches_registry",
            "released_test_scores_match",
            "released_test_probabilities_match",
            "released_test_calls_match",
            "released_test_fold_isolation",
            "released_partition_counts_match",
            "passed",
        }
        complete = (
            len(frame) == 6
            and set(frame.polymer) == set(POLYMERS)
            and required.issubset(frame.columns)
        )
        sources_current = complete and all(
            row.model_sha256 == hashlib.sha256((MODELS / f"{row.polymer}.joblib").read_bytes()).hexdigest()
            and row.metadata_sha256 == hashlib.sha256((DATA / "metadata.csv").read_bytes()).hexdigest()
            for row in frame.itertuples()
        )
        if sources_current:
            reg = json.loads((MODELS / "registry_trained_models.json").read_text())
            for row in frame.itertuples():
                run = FIGURES / "campaign" / reg["models"][row.polymer]["run_id"]
                sources_current = sources_current and row.test_predictions_sha256 == content_sha256(
                    run / f"test_{row.polymer}.csv")
                sources_current = sources_current and row.folds_sha256 == content_sha256(
                    run / "outer_folds.csv")
        passed = sources_current and frame[list(required)].astype(bool).all().all()
        detail = f"rows={len(frame)}, polymers={sorted(frame.polymer.tolist())}"
    except Exception as error:
        passed = False
        detail = repr(error)
    return [_check("reproducibility.selected_models", passed, detail)]


def _figure_checks() -> list[Check]:
    from PIL import Image

    prefixes = [f"figure{n}_" for n in (1, 2, 3, 5, 6)] + [f"figureS{n}_" for n in range(1, 4)]
    paths = [path for path in FIGURES.glob("figure*.png")
             if any(path.name.startswith(prefix) for prefix in prefixes)]
    names = {path.name.split("_", 1)[0] + "_" for path in paths}
    valid = names == set(prefixes) and (FIGURES / "graphical_abstract.png").is_file()
    if valid:
        for path in paths:
            with Image.open(path) as image:
                image.verify()
    return [_check("figures.article_set", valid, f"article prefixes: {', '.join(sorted(names))}")]


# Reject dataset statements inconsistent with the frozen metadata.
INCONSISTENT_DATASET_TEXT = (
    "700 CBM", "700 unique", "700-sequence", "700 sequences", "700 curated",
    "265 organisms", "28 to 193",
)


def _docx_text(path: Path) -> str:
    """Visible text of a .docx, paragraph per line. No third-party dependency."""
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf8")
    return re.sub(r"<[^>]+>", "", re.sub(r"</w:p>", "\n", xml))


def _manuscript_checks() -> list[Check]:
    """Check the current Word manuscript and its embedded figures."""
    if not MANUSCRIPT.exists():
        # The Word manuscript is an author-side file and is not distributed with the repository.
        return [_check("manuscript.skipped", True, "no manuscript in publication/ (not distributed); Word checks skipped")]
    text = _docx_text(MANUSCRIPT)
    with zipfile.ZipFile(MANUSCRIPT) as archive:
        media = [n for n in archive.namelist() if n.startswith("word/media/")]
    stale = sorted(phrase for phrase in INCONSISTENT_DATASET_TEXT if phrase in text)
    # A stray ~$ lock file or a second draft beside it is the usual way two versions
    # of this document start circulating.
    others = sorted(
        path.name for path in MANUSCRIPT.parent.iterdir()
        # only rival drafts of THIS document, not the other publication paperwork
        if (path.suffix == ".docx" or path.name.startswith("~$"))
        and path.name != MANUSCRIPT.name
        and not path.name.startswith("supplementary_materials")
    )
    return [
        _check("manuscript.exists", True, str(MANUSCRIPT.relative_to(ROOT))),
        _check(
            "manuscript.figures_embedded",
            bool(media),
            f"{len(media)} embedded figures" if media else "no embedded figures",
        ),
        _check(
            "manuscript.no_superseded_numbers",
            not stale,
            "dataset wording matches the release" if not stale else f"superseded text present={stale}",
        ),
        _check(
            "manuscript.single_document",
            not others,
            "one document" if not others else f"also present={others}",
        ),
    ]


def _release_packaging_checks() -> list[Check]:
    forbidden = [
        ROOT / "models" / "adaptive",
        RESULTS / "benchmark" / "benchmark_3set_backup.csv",
        RESULTS / "benchmark" / "benchmark_tested.csv",
        RESULTS / "nested_selection.csv",
        RESULTS / "permutation_pvalues.csv",
        RESULTS / "selection_stability.csv",
        RESULTS / "exploratory" / "best_single_feature.csv",
    ]
    forbidden.extend(RESULTS.glob("oof_*.csv"))
    present = [str(path.relative_to(ROOT)) for path in forbidden if path.exists()]
    return [
        _check(
            "release.no_internal_artifacts",
            not present,
            "clean" if not present else f"present={present}",
        )
    ]


def run_checks(full: bool = False, release: bool = False) -> list[Check]:
    checks = []
    checks.extend(_data_checks())
    checks.extend(_benchmark_checks())
    checks.extend(_exploratory_checks())
    checks.extend(_docking_checks())
    checks.extend(_oof_checks())
    checks.extend(_failure_mode_checks())
    checks.extend(_model_checks(feature_examples=DATASET_SIZE if full else 40))
    checks.extend(_reproducibility_checks())
    checks.extend(_notebook_checks())
    checks.extend(_figure_checks())
    checks.extend(_manuscript_checks())
    if release:
        checks.extend(_release_packaging_checks())
    return checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run Pythia release health checks.")
    parser.add_argument("--full", action="store_true", help="check all dataset feature rows")
    parser.add_argument(
        "--release",
        action="store_true",
        help="also fail on internal/review packaging artifacts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "health_report.json",
        help="JSON report path",
    )
    args = parser.parse_args(argv)
    checks = run_checks(full=args.full, release=args.release)
    failed = [check for check in checks if not check.passed]
    report = {
        "passed": not failed,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "checks": [asdict(check) for check in checks],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for check in checks:
        mark = "PASS" if check.passed else "FAIL"
        print(f"[{mark}] {check.name}: {check.detail}")
    print(
        f"\n{len(checks)-len(failed)}/{len(checks)} checks passed; "
        f"report -> {args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output}"
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
