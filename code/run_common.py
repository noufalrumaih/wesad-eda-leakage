# Functions from run.py, used by realtest.py and prep_split.py (run.py starts the experiment
# when imported, so it can't be imported). Keep SMOTE, the AE, the grids and the tuning the same
# as in run.py, otherwise the results can't be compared with results_ov*.csv.
import itertools
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, GroupKFold
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             recall_score, precision_score, roc_auc_score, confusion_matrix)

SEEDS = range(10)
F1 = ['mean', 'std', 'min', 'max', 'ptp']
F3 = F1 + ['slope', 'd1_mean_abs', 'd1_std', 'tonic_mean', 'phasic_std',
           'scr_count', 'scr_amp_mean']
F4 = F3 + ['hr_mean', 'sdnn', 'rmssd']
ENC = [192, 128, 96, 64, 48, 32, 16]
DEC = [32, 48, 64, 96, 128, 192]
FSETS = ['F1', 'F2_leakyAE', 'F2_cleanAE', 'F3', 'F4']
CLFS = ['SVM', 'KNN', 'RF', 'LR']


def load_data(ov):
    df = pd.read_csv(f'windows_{ov}.csv')
    raw = np.load(f'raw_{ov}.npy')
    return df, raw, df.y.values, df.subject.values


def smote(X, y, g, k=5, seed=0):
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(y, return_counts=True)
    maj = cnt.max()
    Xs, ys, gs = [X], [y], [g]
    for c, n in zip(cls, cnt):
        need = maj - n
        if need <= 0:
            continue
        Xc, gc = X[y == c], g[y == c]
        d = ((Xc[:, None, :] - Xc[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, 1)[:, :min(k, len(Xc) - 1)]
        base = rng.integers(0, len(Xc), need)
        nb = nn[base, rng.integers(0, nn.shape[1], need)]
        lam = rng.random((need, 1))
        Xs.append(Xc[base] + lam * (Xc[nb] - Xc[base]))
        ys.append(np.full(need, c))
        gs.append(gc[base])
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)


def fit_ae(raw, seed=0):
    lo, hi = raw.min(), raw.max()
    Z = (raw - lo) / (hi - lo)
    ae = MLPRegressor(hidden_layer_sizes=ENC + DEC, activation='tanh', solver='adam',
                      learning_rate_init=1e-3, max_iter=300, batch_size=64,
                      random_state=seed, tol=1e-6, n_iter_no_change=30)
    ae.fit(Z, Z)
    return ae, lo, hi


def encode(ae, lo, hi, raw):
    h = (raw - lo) / (hi - lo)
    for W, b in zip(ae.coefs_[:len(ENC)], ae.intercepts_[:len(ENC)]):
        h = np.tanh(h @ W + b)
    return h


def make(name, p):
    if name == 'SVM':
        return SVC(kernel='rbf', C=p[0], gamma=p[1], random_state=0)
    if name == 'KNN':
        return KNeighborsClassifier(n_neighbors=p[0])
    if name == 'LR':
        return LogisticRegression(C=p[0], max_iter=2000)
    return RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=1)


GRID = {'SVM': list(itertools.product([0.1, 1, 10, 100], ['scale', 0.01, 0.1])),
        'KNN': [(k,) for k in [1, 3, 5, 7, 9, 15]],
        'LR': [(c,) for c in [0.01, 0.1, 1, 10]],
        'RF': [None]}


def score_of(m, X):
    if hasattr(m, 'decision_function'):
        return m.decision_function(X)
    return m.predict_proba(X)[:, 1]


def tune(name, X, y, g, grouped, inner_smote):
    if len(GRID[name]) == 1:
        return GRID[name][0]
    cv = GroupKFold(5) if grouped else StratifiedKFold(5, shuffle=True, random_state=0)
    best, bp = -1, None
    splits = list(cv.split(X, y, g))
    for p in GRID[name]:
        sc = []
        for tr, va in splits:
            Xt, yt = X[tr], y[tr]
            if inner_smote:
                Xt, yt, _ = smote(Xt, yt, g[tr])
            m = make(name, p).fit(Xt, yt)
            sc.append(f1_score(y[va], m.predict(X[va]), average='macro'))
        if np.mean(sc) > best:
            best, bp = np.mean(sc), p
    return bp


def metrics(yt, yp, s):
    # as in run.py, plus the confusion counts (needed for pooled metrics)
    out = dict(acc=accuracy_score(yt, yp), f1=f1_score(yt, yp, average='macro'),
               bacc=balanced_accuracy_score(yt, yp), rec_stress=recall_score(yt, yp, zero_division=0),
               prec_stress=precision_score(yt, yp, zero_division=0))
    out['auc'] = roc_auc_score(yt, s) if len(np.unique(yt)) == 2 else np.nan
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    out.update(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    return out


def outer_splits(split, y, g):
    if split == 'LOSO':
        for s in np.unique(g):
            yield s, np.where(g != s)[0], np.where(g == s)[0]
    else:
        for seed in SEEDS:
            sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)
            tr, te = next(sss.split(np.zeros(len(y)), y))
            yield seed, tr, te


class Features:
    # feature matrix for all windows; AE features are cached per training set

    def __init__(self, df, raw):
        self.df, self.raw, self.cache = df, raw, {}

    def get(self, fset, split, fold, tr):
        if fset == 'F1':
            return self.df[F1].values
        if fset == 'F3':
            return self.df[F3].values
        if fset == 'F4':
            return self.df[F4].values
        key = 'all' if fset == 'F2_leakyAE' else (split, fold)
        if key not in self.cache:
            idx = np.arange(len(self.raw)) if fset == 'F2_leakyAE' else tr
            ae, lo, hi = fit_ae(self.raw[idx])
            self.cache[key] = encode(ae, lo, hi, self.raw)
        return self.cache[key]


def macro_f1_from_counts(tp, fp, fn, tn):
    f_s = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f_n = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    return (f_s + f_n) / 2
