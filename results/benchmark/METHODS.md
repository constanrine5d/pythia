# Benchmark design

```
  Task            six independent binary endpoints, one per polymer
  Evaluation      leave-one-fold-out over five sequence-grouped folds. Whole MMseqs2
                  clusters (>=50% identity, 80% coverage) sit in exactly one fold, so a
                  protein is never scored by a model trained on its assigned sequence cluster.
  Repeats         five seeds. Deterministic estimators are fitted once per fold and the
                  result reused, which changes no number.
  Prediction      the five seed predictions are averaged, giving one out-of-fold score
                  per protein per endpoint.
  Features        a full factorial over four sequence-only blocks -- amino-acid
                  composition (21), ProtParam globals (15), reduced-alphabet class
                  fractions (6) and adjacent class pairs (36). All 2^4-1 = 15 non-empty
                  combinations are run, so each block is priced alone and in every
                  context of the others rather than only at its position in one
                  arbitrary additive ladder. No structure and no surface.
  Models          24 fixed classifier configurations, each reported with its
                  family-specific stored-parameter count. Multinomial naive Bayes
                  uses training-fitted min–max scaling with clip=True to keep
                  held-out inputs in [0, 1].
  Floor           three trivial baselines. Random scores, all-positive and all-negative.
                  Constant rules give AUC 0.5, AP = prevalence and MCC exactly 0.
                  Random scores have expected AUC 0.5, but realized ranking and
                  decision metrics fluctuate.
  Uncertainty     a sequence-grouped bootstrap resamples whole clusters 4000 times.
                  These cell-level intervals disclose the training-stage search; they
                  are not used for endpoint inference after model selection. Current fixed-recipe comparison
                  uses all pair-exclusion test predictions in grouped_evaluation.py.
  Hardware        CPU; endpoint jobs use single-threaded estimators.
```
