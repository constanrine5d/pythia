# Licensing and third-party material

The repository's
MIT license applies only to Pythia-authored code and other material for which the authors
hold the relevant rights; it does not replace third-party data or software terms.

## Current sequence-only release

Pythia-authored Python code, notebooks, original figures, and figure builders are
released under the repository's [`LICENSE`](LICENSE) (MIT). The trained model files and
their browser exports are derived from the source dataset and carry its CC BY-NC 4.0
terms (see below).

The pipeline computes amino-acid descriptors and fits scikit-learn, XGBoost, LightGBM,
and CatBoost estimators. MMseqs2 is used only when rebuilding sequence groups. No
structure file, predicted structure, or surface map is required for fitting or using the
released sequence models. The structures under `data/docking/` are used only for the docking comparison.

Important upstream licenses include:

| component | upstream license | role |
|---|---|---|
| MMseqs2 | MIT | sequence clustering |
| NumPy, SciPy, pandas, scikit-learn, Biopython | BSD/BSD-style | analysis and descriptors |
| XGBoost | Apache-2.0 | candidate estimator |
| LightGBM | MIT | candidate estimator |
| CatBoost | Apache-2.0 | candidate estimator |
| Matplotlib | PSF-based/BSD-compatible | figures |
| Jupyter/nbformat/nbclient | BSD-3-Clause | executable notebooks |

The environment file installs these packages from Conda channels; their source code or
binaries are not vendored here. Consult each upstream package for complete terms.

## Assay and sequence data

`data/metadata.csv` is derived from the supporting information of:

> Rennison AP, Fernandez-Macgregor J, Melot J, et al. *ChemSusChem*.
> 2025;18:e202500468. <https://doi.org/10.1002/cssc.202500468>

The article and supporting material are distributed under **CC BY-NC 4.0**. Reuse,
distribution, and adaptation require attribution and are limited to non-commercial
purposes under that license. The exact source-workbook hash, curation rule, and derived
file hash are in `data/provenance.json`; the workbook itself is obtained from the source
article rather than duplicated in this repository.

The trained models (`models/*.joblib` and the JSON exports used by the web interface) are
derived from that dataset and carry the same terms: attribution, and non-commercial use
only. Pythia's MIT license does not grant additional rights to the source-derived dataset
or to the trained models. Users contemplating commercial use should obtain appropriate
permission from the data rights holders.

## Structures

[The receptor provenance table](data/docking/receptor_provenance.csv) records the source
of each prepared receptor. Receptors derived from the [AlphaFold Protein Structure
Database](https://alphafold.ebi.ac.uk/faq) retain its CC BY 4.0 terms. They were cropped
to the assayed CBM and prepared for Vina. The experimental labels remain under the
source assay's CC BY-NC 4.0 terms. Cite Jumper et al. (2021) for AlphaFold2 and the
AlphaFold Protein Structure Database where applicable.

## Required attribution

Users of the analytical data should cite Rennison et al. (2025). Users who rebuild the
sequence groups should cite Steinegger and Söding (2017).
