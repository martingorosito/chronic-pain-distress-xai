"""Helper functions: data preparation, metrics, meta-analysis, Tsetlin Machine clauses and plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (enables IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.metrics import (auc, brier_score_loss, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, OneHotEncoder

CLASS_NAMES = ['C1', 'C2', 'C3', 'C4']
# Each outcome class is compared with the reference class C1 in a separate binary dataset.
OUTCOMES = {'C2': 1, 'C3': 2, 'C4': 3}
MODELS = ['Logit', 'CatBoostClassifier', 'TMClassifier']
METRICS = ['roc_auc', 'f1_weighted', 'precision', 'recall', 'NPV', 'specificity', 'mcc', 'brier']


# ----------------------------------------------------------------------------- Data

def get_binary_dataset(df, outcome, target='Target'):
    """Rows of the reference class C1 and of `outcome`, with a 0/1 target (1 = outcome)."""
    data = df[df[target].isin([0, OUTCOMES[outcome]])].copy()
    data[target] = (data[target] == OUTCOMES[outcome]).astype(int)
    return data.reset_index(drop=True)


def feature_groups(x, dtypes):
    """Feature names by type, and `x` with its columns ordered numerical, ordinal, boolean, categorical."""
    groups = {g: list(dtypes.get(g) or []) for g in ['Numerical', 'Ordinal', 'Boolean', 'Categorical']}
    order = groups['Numerical'] + groups['Ordinal'] + groups['Boolean'] + groups['Categorical']
    return x[order], groups


def _to_int(X):
    return pd.DataFrame(np.rint(X)).astype(int)


def prepare_features(x_train, x_test, groups):
    """Impute and encode the training and test sets (all steps fitted on the training set).

    Returns (x_train_bb, x_test_bb, x_train_tm, x_test_tm):
    - *_bb: for Logistic Regression and CatBoost. Numerical and ordinal features scaled to [0, 1],
      binary features unchanged, categorical features one-hot encoded.
    - *_tm: for the Tsetlin Machine (0/1 only). Numerical features binned into quartiles and
      one-hot encoded, ordinal and categorical features one-hot encoded, binary features unchanged.
    """
    num, ordi, boo, cat = groups['Numerical'], groups['Ordinal'], groups['Boolean'], groups['Categorical']
    columns = list(x_train.columns)

    # Missing values: iterative imputation, bounded by the observed range of each variable
    imputer = IterativeImputer(min_value=x_train.min().values, max_value=x_train.max().values, random_state=0)
    x_train = pd.DataFrame(imputer.fit_transform(x_train), columns=columns)
    x_test = pd.DataFrame(imputer.transform(x_test), columns=columns)

    # Logistic Regression / CatBoost
    pre_bb = ColumnTransformer([
        ('Number', MinMaxScaler(), num),
        ('Ordinal', Pipeline([('to_int', FunctionTransformer(_to_int)), ('scale', MinMaxScaler())]), ordi),
        ('Boolean', FunctionTransformer(_to_int), boo),
        ('Category', Pipeline([('to_int', FunctionTransformer(_to_int)),
                               ('one-hot', OneHotEncoder(handle_unknown='ignore', drop='if_binary', sparse_output=False))]), cat),
    ], sparse_threshold=0)
    xb_train, xb_test = pre_bb.fit_transform(x_train), pre_bb.transform(x_test)
    names_bb = num + ordi + boo + list(pre_bb.named_transformers_['Category']['one-hot'].get_feature_names_out(cat))

    # Tsetlin Machine
    pre_tm = ColumnTransformer([
        ('Number', KBinsDiscretizer(n_bins=4, encode='onehot-dense', strategy='quantile'), num),
        ('Category', Pipeline([('to_int', FunctionTransformer(_to_int)),
                               ('one-hot', OneHotEncoder(handle_unknown='ignore', drop='if_binary', sparse_output=False))]), cat + ordi),
        ('Boolean', FunctionTransformer(_to_int), boo),
    ], sparse_threshold=0)
    xt_train, xt_test = pre_tm.fit_transform(x_train), pre_tm.transform(x_test)
    kbd = pre_tm.named_transformers_['Number']
    bin_names = [f'{var}_[{edges[j]:.2f}, {edges[j + 1]:.2f}]'
                 for var, edges, n in zip(num, kbd.bin_edges_, kbd.n_bins_) for j in range(n)]
    names_tm = bin_names + list(pre_tm.named_transformers_['Category']['one-hot'].get_feature_names_out(cat + ordi)) + boo

    return (pd.DataFrame(xb_train, columns=names_bb), pd.DataFrame(xb_test, columns=names_bb),
            pd.DataFrame(xt_train, columns=names_tm).astype(np.uint32), pd.DataFrame(xt_test, columns=names_tm).astype(np.uint32))


# ----------------------------------------------------------------------------- Models and metrics

def tm_predict_proba(model, X):
    """Probability of the positive class for a tmu TMClassifier: softmax over the scaled class sums."""
    if not np.array_equal(model.X_test, X):
        model.encoded_X_test = model.clause_banks[0].prepare_X(X)
        model.X_test = X.copy()
    proba = np.zeros(X.shape[0])
    for e in range(X.shape[0]):
        class_sums = np.array([
            np.dot(model.weight_banks[i].get_weights(),
                   model.clause_banks[i].calculate_clause_outputs_predict(model.encoded_X_test, e)).astype(np.int32)
            for i in range(model.number_of_classes)], dtype=float)
        class_sums = class_sums * 4 / model.number_of_clauses
        p = np.exp(class_sums) / np.sum(np.exp(class_sums))
        proba[e] = p[1]
    return proba


def get_threshold(y_true, y_proba):
    """Probability threshold that maximises the geometric mean of sensitivity and specificity."""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return thresholds[np.argmax(np.sqrt(tpr * (1 - fpr)))]


def compute_metrics(y_true, y_pred, y_proba):
    """Discrimination, classification and calibration metrics for a binary classifier."""
    return {
        'roc_auc': roc_auc_score(y_true, y_proba),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'NPV': precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        'specificity': recall_score(y_true, y_pred, pos_label=0),
        'mcc': matthews_corrcoef(y_true, y_pred),
        'brier': brier_score_loss(y_true, y_proba),
    }


def bootstrap_metrics(y_true, y_pred, y_proba, n_bootstrap=100, seed=0):
    """Point estimates on the full sample, with bootstrap standard errors and 95% percentile CIs."""
    y_true, y_pred, y_proba = map(np.asarray, (y_true, y_pred, y_proba))
    rng = np.random.default_rng(seed)
    samples = []
    while len(samples) < n_bootstrap:
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) == 2:
            samples.append(compute_metrics(y_true[idx], y_pred[idx], y_proba[idx]))
    samples = pd.DataFrame(samples)
    point = compute_metrics(y_true, y_pred, y_proba)
    return pd.DataFrame({'value': pd.Series(point), 'se': samples.std(),
                         'ci_low': samples.quantile(0.025), 'ci_high': samples.quantile(0.975)})


def random_effects_meta(estimates, std_errors):
    """Random-effects meta-analysis: REML estimate of the between-region variance and
    Hartung-Knapp-Sidik-Jonkman confidence interval. Returns pooled estimate, CI, prediction
    interval, tau^2 and I^2."""
    y, v = np.asarray(estimates, float), np.asarray(std_errors, float) ** 2
    k = len(y)

    w = 1 / v
    mu_fe = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - mu_fe) ** 2)
    tau2 = max(0.0, (q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))   # DerSimonian-Laird start
    for _ in range(500):                                                         # REML fixed-point iterations
        w = 1 / (v + tau2)
        mu = np.sum(w * y) / np.sum(w)
        new = max(0.0, np.sum(w ** 2 * ((y - mu) ** 2 - v)) / np.sum(w ** 2) + 1 / np.sum(w))
        if abs(new - tau2) < 1e-12:
            break
        tau2 = new

    w = 1 / (v + tau2)
    mu = np.sum(w * y) / np.sum(w)
    se_hksj = np.sqrt(np.sum(w * (y - mu) ** 2) / ((k - 1) * np.sum(w)))
    t = stats.t.ppf(0.975, k - 1)
    t_pi = stats.t.ppf(0.975, k - 2) if k > 2 else np.nan
    pi = np.sqrt(tau2 + se_hksj ** 2) * t_pi
    return {'pooled': mu, 'ci_low': mu - t * se_hksj, 'ci_high': mu + t * se_hksj,
            'pi_low': mu - pi, 'pi_high': mu + pi, 'tau2': tau2,
            'I2': max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0}


def odds_ratios(logit_result):
    """Odds ratios with 95% CIs and p-values from a fitted statsmodels Logit model."""
    ci = np.exp(logit_result.conf_int())
    return pd.DataFrame({'OR': np.exp(logit_result.params), 'll': ci[0], 'hl': ci[1],
                         'p_value': logit_result.pvalues}).drop(index='const', errors='ignore')


# ----------------------------------------------------------------------------- Tsetlin Machine clauses

def _clause_literals(tm, clause, the_class, polarity, feat_names):
    n_feats = len(feat_names)
    return [feat_names[k] if k < n_feats else f'¬{feat_names[k - n_feats]}'
            for k in range(2 * n_feats) if tm.get_ta_action(clause, k, the_class, polarity) == 1]


def get_clauses(tm, x, y):
    """One row per clause: class, polarity, literals, precision and number of activations in `x`."""
    class_size = int(tm.number_of_clauses / 2)
    activations = tm.transform(x.values).sum(axis=0)
    rows = []
    for c in range(tm.number_of_classes):
        for p in range(2):
            precision = tm.clause_precision(c, p, x.values, y.values)
            for i in range(class_size):
                literals = _clause_literals(tm, i, c, p, x.columns)
                rows.append({'Class': c, 'Polarity': ['Positive', 'Negative'][p], 'Clause': i,
                             'Literals': ' ∧ '.join(literals), 'Rule length': len(literals),
                             'Precision': precision[i],
                             'Activations': int(activations[(2 * c + p) * class_size + i])})
    return pd.DataFrame(rows)


def source_variable(feature, variables):
    """Original variable of a binary feature: 'OrdVar_1_2' -> 'OrdVar_1' (not 'OrdVar_10')."""
    feature = feature.lstrip('¬')
    for var in variables:
        if feature == var or feature.startswith(f'{var}_'):
            return var
    return None


def get_variable_importance(clauses, variables):
    """Number of clauses of each class that contain at least one literal of each variable."""
    importance = pd.DataFrame(0, index=variables, columns=sorted(clauses['Class'].unique()))
    for _, row in clauses.iterrows():
        literals = row['Literals'].split(' ∧ ') if row['Literals'] else []
        for var in {source_variable(lit, variables) for lit in literals} - {None}:
            importance.loc[var, row['Class']] += 1
    importance['Total'] = importance.sum(axis=1)
    return importance.sort_values('Total', ascending=False)


def get_literal_importance(tm, feat_names):
    """Number of clauses that include each literal (positive and negated), per class."""
    n = len(feat_names)
    frame = pd.DataFrame(index=list(feat_names) + [f'¬{f}' for f in feat_names])
    for c in range(tm.number_of_classes):
        counts = sum(tm.literal_importance(c, negated_features=neg, negative_polarity=pol)
                     for neg in [False, True] for pol in [False, True])
        frame[c] = counts[:2 * n]
    frame['Total'] = frame.sum(axis=1)
    return frame.sort_values('Total', ascending=False)


# ----------------------------------------------------------------------------- Plots

def plot_roc_by_region(curves, title):
    """ROC curve of each held-out region, and their mean +/- one standard deviation."""
    fig, ax = plt.subplots(figsize=(8, 8))
    grid = np.linspace(0, 1, 100)
    tprs, aucs = [], []
    for region, (fpr, tpr, roc_auc) in curves.items():
        ax.plot(fpr, tpr, lw=1, alpha=0.4, label=f'{region} (AUC = {roc_auc:.2f})')
        interp = np.interp(grid, fpr, tpr)
        interp[0] = 0.0
        tprs.append(interp)
        aucs.append(roc_auc)
    mean_tpr, std_tpr = np.mean(tprs, axis=0), np.std(tprs, axis=0)
    mean_tpr[-1] = 1.0
    ax.plot(grid, mean_tpr, color='b', lw=2, label=rf'Mean ROC (AUC = {auc(grid, mean_tpr):.2f} $\pm$ {np.std(aucs):.2f})')
    ax.fill_between(grid, np.maximum(mean_tpr - std_tpr, 0), np.minimum(mean_tpr + std_tpr, 1),
                    color='grey', alpha=0.2, label=r'$\pm$ 1 std. dev.')
    ax.plot([0, 1], [0, 1], linestyle='--', color='r', label='Chance')
    ax.set(xlim=[-0.05, 1.05], ylim=[-0.05, 1.05], xlabel='False positive rate', ylabel='True positive rate', title=title)
    ax.legend(loc='lower right')
    return fig


def plot_calibration(y_trues, y_probas, title, n_bins=5):
    """Calibration curve (quantile bins) averaged over the held-out regions."""
    curves = [calibration_curve(yt, yp, n_bins=n_bins, strategy='quantile') for yt, yp in zip(y_trues, y_probas)]
    fop = np.mean([c[0] for c in curves], axis=0)
    mpv = np.mean([c[1] for c in curves], axis=0)
    sd = np.std([c[0] for c in curves], axis=0)
    slope, intercept = np.polyfit(mpv, fop, 1)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], linestyle='--', color='black')
    ax.plot(mpv, fop, marker='.', label=f'Slope {slope:.3f}, intercept {intercept:.3f}')
    ax.fill_between(mpv, np.maximum(fop - sd, 0), np.minimum(fop + sd, 1), color='grey', alpha=0.2, label=r'$\pm$ 1 std. dev.')
    ax.set(xlabel='Mean predicted value', ylabel='Fraction of positives', title=title)
    ax.grid()
    ax.legend(loc='lower right')
    return fig


def plot_odds_ratios(or_df, title, alpha=0.05):
    """Forest plot of the statistically significant odds ratios, sorted by size."""
    data = or_df[or_df['p_value'] <= alpha].sort_values('OR')
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(data) + 1)))
    ypos = np.arange(len(data))
    ax.errorbar(data['OR'], ypos, xerr=[data['OR'] - data['ll'], data['hl'] - data['OR']],
                fmt='D', color='k', ecolor='grey', capsize=3)
    ax.axvline(1, color='k', linestyle='-.', linewidth=0.8)
    ax.set_xscale('log')
    ax.set_yticks(ypos, data.index)
    for y, (_, r) in zip(ypos, data.iterrows()):
        ax.annotate(f"{r['OR']:.2f} ({r['ll']:.2f}-{r['hl']:.2f})", (1.02, y), xycoords=('axes fraction', 'data'), va='center')
    ax.set_xlabel('Odds ratio (95% CI, log scale)')
    ax.set_title(title)
    ax.grid(True, axis='x', linestyle='-.', linewidth=0.5)
    return fig


def plot_meta_forest(by_region, pooled, metrics, labels, title):
    """Forest plots (one panel per metric) of the region estimates with 95% CIs and the pooled
    random-effects estimate (diamond = CI, line = prediction interval)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 0.6 * len(by_region) + 2.5), sharey=True)
    regions = list(by_region['region'])
    ypos = np.arange(len(regions), 0, -1)
    for ax, metric, label in zip(np.atleast_1d(axes), metrics, labels):
        est = by_region[metric].values
        low, high = by_region[f'{metric}_ci_low'].values, by_region[f'{metric}_ci_high'].values
        # A percentile bootstrap CI need not contain the full-sample estimate (small regions,
        # skewed metrics such as MCC), so the error bar lengths are clipped at zero.
        xerr = [np.clip(est - low, 0, None), np.clip(high - est, 0, None)]
        ax.errorbar(est, ypos, xerr=xerr, fmt='s', color='k', ecolor='grey', capsize=3)
        p = pooled[metric]
        ax.fill([p['ci_low'], p['pooled'], p['ci_high'], p['pooled']], [0, 0.25, 0, -0.25], color='tab:blue')
        ax.plot([p['pi_low'], p['pi_high']], [0, 0], color='tab:blue', lw=1)
        ax.axvline(p['pooled'], color='tab:blue', linestyle=':', lw=0.8)
        ax.set_xlabel(label)
        ax.set_title(f"{p['pooled']:.2f} [{p['ci_low']:.2f}, {p['ci_high']:.2f}], I² = {100 * p['I2']:.0f}%", fontsize=10)
        ax.grid(True, axis='x', linestyle='-.', linewidth=0.5)
    axes = np.atleast_1d(axes)
    axes[0].set_yticks(list(ypos) + [0], regions + ['Pooled'])
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def save_figure(fig, path, formats=('png', 'svg'), dpi=300):
    """Save a figure in the given formats."""
    for fmt in formats:
        fig.savefig(f'{path}.{fmt}', format=fmt, dpi=dpi, bbox_inches='tight')
