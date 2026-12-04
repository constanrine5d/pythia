# Pythia

![Graphical abstract showing an input CBM sequence and illustrative Pythia binding decisions for Avicel, chitin, starch, PET, LDPE and PS.](graphical_abstract.png)

Pythia ranks carbohydrate-binding module (CBM) sequences for polymer-binding assays. It provides six sequence-based random forests, one per polymer. Predictions are intended for prescreening and require experimental confirmation.

[Use the web tool](https://constanrine5d.github.io/pythia-website/) · [Open the notebooks](notebooks/) · [Reproduce the analyses](#reproduce-the-analyses)

## Predict from a FASTA file

Create the environment in [environment.yml](environment.yml) and run:

```bash
python -m pythia.predict input.fasta -o predictions.csv
```

Use isolated CBM sequences and a unique FASTA header for each candidate. The raw score determines rank. The calibrated probability and the saved threshold determine the binding call.

## Data and results

- [Curated sequences and assay data](data/) from the [Rennison et al. binding screen](https://doi.org/10.1002/cssc.202500468).
- [Grouped evaluation](notebooks/04_benchmark.ipynb) of 360 setups per polymer, with separate training, validation and test folds for each fit.
- [100-seed campaign](notebooks/05_select_and_calibrate.ipynb) and [released models](models/registry_trained_models.json). Selecting models by test AUC makes their reported test performance optimistic. The study did not evaluate an independent experimental dataset.
- [PET docking inputs and scores](data/docking/) for all 703 CBMs with usable PET labels.

The [model registry](models/registry_trained_models.json) supplies thresholds, test metrics and model identifiers to the predictor and figure builders.

## Reproduce the analyses

Create and activate the environment in [environment.yml](environment.yml). Run notebooks 01–05 in order from the `notebooks` directory, or run this command from the repository root:

```bash
cd notebooks
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 0[1-5]_*.ipynb
```

| Notebook | Rebuilds | Figures |
| --- | --- | --- |
| [01 Data and folds](notebooks/01_data_and_folds.ipynb) | Assay tables, MMseqs2 homology clusters and the shared five-fold assignment | Graphical abstract, 2, S1 |
| [02 Sequence features](notebooks/02_features.ipynb) | Four feature sets and their 15 combinations | S2 |
| [03 Sequence signals](notebooks/03_sequence_signals.ipynb) | Family binding rates and single-feature AUCs | Inputs for Figure 3 |
| [04 Grouped evaluation](notebooks/04_benchmark.ipynb) | All classifier fits, validation calibration, test metrics and bootstrap intervals | 5, S3 |
| [05 Release campaign](notebooks/05_select_and_calibrate.ipynb) | 100 fold assignments, 600 random forests, release selection and paired comparisons | 1, 3, 6 |

Figures 1 and 3 include campaign results, so they are assembled after the campaign is fitted. The notebooks display the figures and write the full-resolution PNGs and generated tables under `figure-build/`. Use the pinned MMseqs2 18 release to rebuild the published clusters. The manuscript images were rendered with `rsvg-convert` 2.56.3 and Arial for Figure 3. Other renderer or font versions can produce small pixel differences. [MMseqs2 18-8cc5c](https://github.com/soedinglab/MMseqs2/releases/tag/18-8cc5c)

Notebook 04 trains all 360 classifier and feature-set combinations for each polymer. It uses ten distinct three-fold training assignments per setup. The default `recalculate = True` fits all classifiers and compares the scores with the published files. An interrupted search resumes from `figure-build/classifier_search/`. For a quicker run, set `recalculate = False` to start from the published scores and recompute the evaluation and figures. The full classifier search took about 27 minutes with eight workers in the reference run.

PET docking is a separate workflow. See [the prepared inputs, Vina procedure and Figure 4 rendering instructions](data/docking/).

Pythia-authored code is MIT licensed. Source-derived data and trained models are available under CC BY-NC 4.0. See [LICENSES.md](LICENSES.md).
