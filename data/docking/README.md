# PET docking inputs

The benchmark uses a rigid CBM receptor and a flexible PET tetramer whose connectivity is from PubChem CID 130323426. Open Babel 3.1.1 built the conformer, added hydrogens and assigned Gasteiger charges. The conformer was used without energy minimization. PDBFixer 1.12.0 and Meeko 0.8.0 were used for receptor preparation. The blind and focused searches adapt the protocol of Long et al. [PubChem](https://pubchem.ncbi.nlm.nih.gov/compound/130323426) · [Long et al.](https://doi.org/10.1016/j.biortech.2026.135279)

`receptors.tar.gz` contains prepared receptors and blind-search boxes for all 703 CBMs. `ligand.pdbqt` and `protocol.json` record the exact ligand input and search settings. `receptor_provenance.csv` links the prepared receptors to their source structures. `vina_scores.csv` contains the three focused-search scores for each CBM. The Figure 4 renderer ranks by the lowest score and uses the saved APR314 coordinates and pose.

To regenerate the scores after Notebook 01, run `python -m pythia.docking --vina /path/to/vina --output pet-docking-rerun` from the repository root. See [AutoDock Vina 1.2.7](https://github.com/forlilab/AutoDock-Vina/releases/tag/v1.2.7) and [structure attribution](../../LICENSES.md#structures).

To render Figure 4, run Notebook 01 first. From the repository root, with PyMOL 3.1.0 installed in the active environment, run:

```bash
python -m pythia.article.render_pose data/docking figure-build
python -m pythia.article.docking_figure figure-build
```
