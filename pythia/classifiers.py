"""The classifiers we compare, with a parameter count for each family.

`n_parameters` means: the number of real values the fitted model must store in order
to make a prediction, excluding hyperparameters. That is comparable across families
only with the caveats below, which are recorded per model in `param_basis`:

  linear / discriminant   coefficients and intercepts
  naive Bayes             per-class per-feature statistics plus priors
  kernel SVM              support vectors, dual coefficients, intercepts
  trees / ensembles       one value per node (split feature, threshold, leaf value)
  neural                  weight matrices plus biases
  instance-based (kNN)    the stored training set; reported but flagged, because a
                          non-parametric model has no learned parameters at all

The point of reporting it is that capacity and performance are not aligned here:
models spanning five orders of magnitude in parameter count reach similar accuracy,
This is descriptive. It does not show that architecture has no effect, or that
the data impose a performance ceiling.
"""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier, HistGradientBoostingClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False
try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except Exception:
    HAVE_LGBM = False
try:
    from catboost import CatBoostClassifier
    HAVE_CAT = True
except Exception:
    HAVE_CAT = False


def _std(est):
    return Pipeline([('scale', StandardScaler()), ('model', est)])


def _minmax(est, *, clip=False):
    return Pipeline([('scale', MinMaxScaler(clip=clip)), ('model', est)])


def build_classifiers(seed):
    """name -> (estimator, stochastic, family, param_basis).

    `stochastic` marks models whose fit depends on the seed. Deterministic models are
    fitted once per fold and the result reused across seeds; that is an efficiency
    measure only and changes no number.
    """
    z = {}
    z['logreg_l2'] = (_std(LogisticRegression(penalty='l2', C=0.1, max_iter=5000,
                                              class_weight='balanced')),
                      False, 'linear', 'coefficients + intercept')
    # liblinear shuffles coordinates internally, so it needs random_state to be
    # reproducible and must be treated as seed-dependent rather than deterministic.
    z['logreg_l1'] = (_std(LogisticRegression(penalty='l1', C=0.1, solver='liblinear',
                                              max_iter=5000, class_weight='balanced',
                                              random_state=seed)),
                      True, 'linear', 'non-zero coefficients + intercept')
    z['gaussian_nb'] = (_std(GaussianNB()), False, 'naive_bayes',
                        'per-class mean and variance per feature + priors')
    # Held-out values can lie outside training extrema. Multinomial NB requires
    # nonnegative inputs, so keep transformed validation/test values in [0, 1].
    z['multinomial_nb'] = (_minmax(MultinomialNB(), clip=True), False, 'naive_bayes',
                           'per-class feature log-probabilities + priors')
    z['bernoulli_nb'] = (_minmax(BernoulliNB(binarize=0.5)), False, 'naive_bayes',
                         'per-class feature log-probabilities + priors')
    z['lda'] = (_std(LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
                False, 'discriminant', 'coefficients + intercept')
    z['qda'] = (_std(QuadraticDiscriminantAnalysis(reg_param=0.5)), False, 'discriminant',
                'per-class mean and covariance')
    z['knn_5'] = (_std(KNeighborsClassifier(n_neighbors=5)), False, 'instance',
                  'stored training set (non-parametric)')
    z['knn_15'] = (_std(KNeighborsClassifier(n_neighbors=15)), False, 'instance',
                   'stored training set (non-parametric)')
    z['svm_linear'] = (_std(SVC(kernel='linear', C=0.1, probability=True,
                                class_weight='balanced', random_state=seed)),
                       True, 'svm', 'support vectors + dual coefficients')
    z['svm_rbf'] = (_std(SVC(kernel='rbf', C=1.0, gamma='scale', probability=True,
                             class_weight='balanced', random_state=seed)),
                    True, 'svm', 'support vectors + dual coefficients')
    z['decision_tree'] = (DecisionTreeClassifier(max_depth=5, min_samples_leaf=10,
                                                 class_weight='balanced', random_state=seed),
                          True, 'tree', 'one value per node')
    z['random_forest'] = (RandomForestClassifier(n_estimators=400, max_depth=6,
                                                 min_samples_leaf=5, class_weight='balanced',
                                                 random_state=seed, n_jobs=1),
                          True, 'ensemble', 'one value per node, summed over trees')
    z['extra_trees'] = (ExtraTreesClassifier(n_estimators=400, max_depth=6,
                                             min_samples_leaf=5, class_weight='balanced',
                                             random_state=seed, n_jobs=1),
                        True, 'ensemble', 'one value per node, summed over trees')
    z['adaboost'] = (AdaBoostClassifier(n_estimators=200, learning_rate=0.5,
                                        random_state=seed),
                     True, 'ensemble', 'one value per node, summed over weak learners')
    z['hist_gb'] = (HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                                   learning_rate=0.05, min_samples_leaf=20,
                                                   l2_regularization=1.0,
                                                   early_stopping='auto',
                                                   validation_fraction=0.1,
                                                   n_iter_no_change=10,
                                                   random_state=seed),
                    True, 'boosting', 'one value per leaf, summed over trees')
    if HAVE_XGB:
        z['xgboost'] = (XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                      subsample=0.8, colsample_bytree=0.8,
                                      reg_lambda=1.0, eval_metric='logloss',
                                      random_state=seed, n_jobs=1, verbosity=0),
                        True, 'boosting', 'one value per node, summed over trees')
    if HAVE_LGBM:
        z['lightgbm'] = (LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8,
                                        learning_rate=0.05, subsample=0.8,
                                        colsample_bytree=0.8, reg_lambda=1.0,
                                        class_weight='balanced', random_state=seed,
                                        n_jobs=1, verbose=-1),
                        True, 'boosting', 'one value per leaf, summed over trees')
    if HAVE_CAT:
        z['catboost'] = (CatBoostClassifier(iterations=200, depth=4, learning_rate=0.05,
                                            l2_leaf_reg=3.0, random_seed=seed,
                                            verbose=0, allow_writing_files=False,
                                            thread_count=1),
                         True, 'boosting', 'one value per leaf, summed over trees')
    z['mlp_1layer'] = (_std(MLPClassifier((64,), alpha=1.0, max_iter=800,
                                          early_stopping=True, n_iter_no_change=25,
                                          validation_fraction=0.1,
                                          random_state=seed)),
                       True, 'neural', 'weights + biases')
    z['mlp_2layer'] = (_std(MLPClassifier((64, 32), alpha=1.0, max_iter=800,
                                          early_stopping=True, n_iter_no_change=25,
                                          validation_fraction=0.1,
                                          random_state=seed)),
                       True, 'neural', 'weights + biases')
    z['mlp_3layer'] = (_std(MLPClassifier((128, 64, 32), alpha=1.0, max_iter=800,
                                          early_stopping=True, n_iter_no_change=25,
                                          validation_fraction=0.1,
                                          random_state=seed)),
                       True, 'neural', 'weights + biases')

    base = [('lr', _std(LogisticRegression(C=0.1, max_iter=5000, class_weight='balanced'))),
            ('et', ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5,
                                        class_weight='balanced', random_state=seed, n_jobs=1)),
            ('gb', HistGradientBoostingClassifier(max_depth=3, max_iter=150,
                                                  learning_rate=0.05,
                                                  early_stopping='auto',
                                                  validation_fraction=0.1,
                                                  n_iter_no_change=10,
                                                  random_state=seed))]
    z['voting_soft'] = (VotingClassifier(base, voting='soft'), True, 'ensemble',
                        'sum over member models')
    z['stacking_lr'] = (StackingClassifier(
                            base,
                            final_estimator=LogisticRegression(C=1.0, max_iter=5000),
                            cv=3, n_jobs=1),
                        True, 'ensemble', 'sum over members + meta-learner coefficients')
    return z


def _tree_nodes(tree):
    try:
        return int(tree.tree_.node_count) * 3
    except Exception:
        return 0


def count_parameters(fitted, n_features, n_train):
    """Best-effort count of stored real values. Returns (count, exact_flag)."""
    m = fitted
    if isinstance(fitted, Pipeline):
        m = fitted.named_steps.get('model', list(fitted.named_steps.values())[-1])
    name = type(m).__name__
    try:
        if name in ('LogisticRegression', 'LinearDiscriminantAnalysis'):
            c = int(np.count_nonzero(m.coef_)) + int(np.size(m.intercept_))
            return c, True
        if name == 'GaussianNB':
            return int(m.theta_.size + m.var_.size + m.class_prior_.size), True
        if name in ('MultinomialNB', 'BernoulliNB'):
            return int(m.feature_log_prob_.size + m.class_log_prior_.size), True
        if name == 'QuadraticDiscriminantAnalysis':
            k = len(m.classes_)
            return int(k * (n_features + n_features * n_features)), True
        if name == 'KNeighborsClassifier':
            return int(n_train * n_features), False          # non-parametric
        if name == 'SVC':
            return int(m.support_vectors_.size + m.dual_coef_.size + np.size(m.intercept_)), True
        if name == 'DecisionTreeClassifier':
            return _tree_nodes(m), True
        if name in ('RandomForestClassifier', 'ExtraTreesClassifier', 'AdaBoostClassifier'):
            return int(sum(_tree_nodes(t) for t in m.estimators_)), True
        if name == 'HistGradientBoostingClassifier':
            n = 0
            for it in m._predictors:
                for p in it:
                    n += int(p.get_n_leaf_nodes())
            return n, True
        if name == 'XGBClassifier':
            df = m.get_booster().trees_to_dataframe()
            return int(len(df)) * 2, True
        if name == 'LGBMClassifier':
            d = m.booster_.dump_model()
            return int(sum(t['num_leaves'] for t in d['tree_info'])) * 2, True
        if name == 'CatBoostClassifier':
            return int(m.tree_count_ * (2 ** m.get_all_params().get('depth', 6))), True
        if name == 'MLPClassifier':
            return int(sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)), True
        if name == 'VotingClassifier':
            return int(sum(count_parameters(e, n_features, n_train)[0]
                           for e in m.estimators_)), True
        if name == 'StackingClassifier':
            tot = sum(count_parameters(e, n_features, n_train)[0] for e in m.estimators_)
            fe = m.final_estimator_
            tot += int(np.size(fe.coef_) + np.size(fe.intercept_))
            return int(tot), True
    except Exception:
        pass
    return -1, False
