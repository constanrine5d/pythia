# Pythia inputs

`metadata.csv` contains the 720 assayed CBM sequences and their assay readings from the supplementary workbook of Rennison et al. (2025). Numeric readings are binding labels, `NB` denotes non-binding, and explicit bad-data markers are excluded for each polymer. `curation_exclusions.csv` lists the nine assayed entries excluded before modeling. `provenance.json` records the source workbook and curation. [Source article](https://doi.org/10.1002/cssc.202500468)

`campaign_seeds.json` records the 100 fold-assignment seeds and their corresponding estimator seeds used to refit the random forests. `docking/` supplies the original Vina scores, pose and prepared search inputs. Notebook 01 regenerates the cluster, fold and assay-summary tables. See [notebook execution](../README.md#reproduce-the-analyses) and [licensing](../LICENSES.md).
