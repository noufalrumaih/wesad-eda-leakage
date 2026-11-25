# Main experiment: leakage ablation on the WESAD wrist windows.
#   split   : random 80:20 (10 seeds) or LOSO
#   prep    : scaler + SMOTE on all windows before splitting ('all') or on train only ('train')
#   overlap : given on the command line, python run.py ov50  /  python run.py ov0
# Feature sets F1, F2 (AE fitted on all windows or on the training fold), F3, F4.
import sys
import time
import warnings
import itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, GroupKFold
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             recall_score, precision_score, roc_auc_score)
from sklearn.inspection import permutation_importance
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings('ignore', category=ConvergenceWarning)
OV = sys.argv[1]
SEEDS = range(10)
F1 = ['mean', 'std', 'min', 'max', 'ptp']
F3 = F1 + ['slope', 'd1_mean_abs', 'd1_std', 'tonic_mean', 'phasic_std',
           'scr_count', 'scr_amp_mean']
F4 = F3 + ['hr_mean', 'sdnn', 'rmssd']
ENC = [192, 128, 96, 64, 48, 32, 16]
DEC = [32, 48, 64, 96, 128, 192]

df = pd.read_csv(f'windows_{OV}.csv')
RAW = np.load(f'raw_{OV}.npy')
Y = df.y.values
G = df.subject.values


# SMOTE (Chawla et al. 2002). Also returns the subject of each base sample so that
# synthetic windows can be assigned to a participant under LOSO.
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


# Autoencoder: 7 encoder + 6 decoder hidden layers + output = 14 layers.
# sklearn only allows one activation for all layers, so tanh everywhere.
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


# classifiers + grids (RF is not tuned)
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
    out = dict(acc=accuracy_score(yt, yp), f1=f1_score(yt, yp, average='macro'),
               bacc=balanced_accuracy_score(yt, yp), rec_stress=recall_score(yt, yp),
               prec_stress=precision_score(yt, yp, zero_division=0))
    out['auc'] = roc_auc_score(yt, s) if len(np.unique(yt)) == 2 else np.nan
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


def feature_matrix(fset, idx_fit, ae_cache, key):
    # features for all windows; the AE is fitted on idx_fit only
    if fset == 'F1':
        return df[F1].values
    if fset == 'F3':
        return df[F3].values
    if fset == 'F4':
        return df[F4].values
    if key not in ae_cache:
        ae, lo, hi = fit_ae(RAW[idx_fit])
        ae_cache[key] = encode(ae, lo, hi, RAW)
    return ae_cache[key]


rows, imps = [], []
ae_cache = {}
t0 = time.time()
FSETS = ['F1', 'F2_leakyAE', 'F2_cleanAE', 'F3', 'F4']
for split in ['random', 'LOSO']:
    for prep in ['all', 'train']:
        for fold, tr, te in outer_splits(split, Y, G):
            for fset in FSETS:
                if fset == 'F2_leakyAE':
                    X = feature_matrix(fset, np.arange(len(Y)), ae_cache, 'all')
                elif fset == 'F2_cleanAE':
                    X = feature_matrix(fset, tr, ae_cache, (split, fold))
                else:
                    X = feature_matrix(fset, None, ae_cache, None)
                if prep == 'all':
                    # leaky version: scale + SMOTE everything, then split (as in the original paper)
                    sc = StandardScaler().fit(X)
                    Xa, ya, ga = smote(sc.transform(X), Y, G, seed=0)
                    n = len(Y)
                    is_syn = np.arange(len(ya)) >= n
                    if split == 'LOSO':
                        te_m = ga == fold
                    else:
                        # same 80:20 rule on the augmented set
                        sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=fold)
                        tra, tea = next(sss.split(np.zeros(len(ya)), ya))
                        te_m = np.zeros(len(ya), bool)
                        te_m[tea] = True
                    Xtr, ytr, gtr = Xa[~te_m], ya[~te_m], ga[~te_m]
                    Xte, yte = Xa[te_m], ya[te_m]
                    inner_smote = False
                else:
                    sc = StandardScaler().fit(X[tr])
                    Xtr0, ytr0, gtr0 = sc.transform(X[tr]), Y[tr], G[tr]
                    Xte, yte = sc.transform(X[te]), Y[te]
                    Xtr, ytr, gtr = smote(Xtr0, ytr0, gtr0, seed=0)
                    inner_smote = True
                for clf in ['SVM', 'KNN', 'RF', 'LR']:
                    if prep == 'train':
                        p = tune(clf, Xtr0, ytr0, gtr0, split == 'LOSO', True)
                    else:
                        p = tune(clf, Xtr, ytr, gtr, split == 'LOSO', False)
                    m = make(clf, p).fit(Xtr, ytr)
                    yp = m.predict(Xte)
                    r = dict(overlap=OV, split=split, prep=prep, fold=str(fold), fset=fset,
                             clf=clf, param=str(p), n_test=len(yte))
                    r.update(metrics(yte, yp, score_of(m, Xte)))
                    rows.append(r)
                    # importance only for RF + F4 in P1-like and P8-like settings (slow)
                    if clf == 'RF' and fset == 'F4' and (
                            (split == 'LOSO' and prep == 'train') or
                            (split == 'random' and prep == 'all')):
                        pi = permutation_importance(m, Xte, yte, scoring='f1_macro',
                                                    n_repeats=20, random_state=0)
                        for fname, v in zip(F4, pi.importances_mean):
                            imps.append(dict(overlap=OV, split=split, prep=prep,
                                             fold=str(fold), feature=fname, imp=v))
            print(OV, split, prep, fold, f'{time.time() - t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(f'results_{OV}.csv', index=False)
        pd.DataFrame(imps).to_csv(f'importance_{OV}.csv', index=False)
print('done', time.time() - t0)
