# Reference benchmark

```
  Task            six independent binary classification tasks, one per polymer
  Evaluation      leave-one-fold-out over five homology-clustered folds. MMseqs2
                  homology clusters (≥50% identity, 80% bidirectional coverage) stay intact.
                  Each CBM is scored by a model trained without its homology cluster.
  Repeats         five seeds. Deterministic estimators are fitted once per fold and the
                  result reused, which changes no number.
  Prediction      the five seed predictions are averaged, giving one out-of-fold score
                  per CBM per polymer.
  Features        a full factorial over four sequence feature sets -- amino-acid
                  composition (21), ProtParam globals (15), reduced-alphabet class
                  fractions (6) and adjacent class pairs (36). All 2^4-1 = 15 non-empty
                  combinations are run, so each feature set is evaluated alone and in every
                  context of the others rather than only at its position in one
                  arbitrary additive ladder. No structure and no surface.
  Models          24 classifier architectures, each reported with its
                  family-specific stored-parameter count. Multinomial naive Bayes
                  uses training-fitted min–max scaling with clip=True to keep
                  test-fold inputs in [0, 1].
  Floor           three trivial baselines. Random scores, all-binding and all-non-binding.
                  Constant rules give AUC 0.5, AP = prevalence and MCC exactly 0.
                  Random scores have expected AUC 0.5, but realized ranking and
                  decision metrics fluctuate.
  Uncertainty     a bootstrap resamples whole homology clusters 4,000 times. These intervals
                  describe each setup before selection. Notebook 03 reports homology-clustered
                  cross-validation with separate validation and test folds.
  Hardware        CPU; polymer jobs use single-threaded estimators.
```
