# Sensitivity check: linearly regress wrist motion (acc_sd) out of every F4 feature
# inside each LOSO training fold, then evaluate under P8 (0% overlap, train-only SMOTE).
import itertools
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, roc_auc_score)

warnings.filterwarnings('ignore')

df0 = pd.read_csv('windows_ov0.csv')
hrv0 = pd.read_csv('windows_ov0_hrv.csv')

F1 = ['mean', 'std', 'min', 'max', 'ptp']
F3 = F1 + ['slope', 'd1_mean_abs', 'd1_std', 'tonic_mean', 'phasic_std',
           'scr_count', 'scr_amp_mean']
F4 = F3 + ['hr_mean', 'sdnn', 'rmssd']

Y = df0.y.values
G = df0.subject.values
M = hrv0['acc_sd'].values.reshape(-1, 1)

GRID = {
    'SVM': list(itertools.product([0.1, 1, 10, 100], ['scale', 0.01, 0.1])),
    'KNN': [(k,) for k in [1, 3, 5, 7, 9, 15]],
    'LR': [(c,) for c in [0.01, 0.1, 1, 10]],
    'RF': [None],
}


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


def make_clf(name, p):
    if name == 'SVM':
        return SVC(kernel='rbf', C=p[0], gamma=p[1], random_state=0)
    if name == 'KNN':
        return KNeighborsClassifier(n_neighbors=p[0])
    if name == 'LR':
        return LogisticRegression(C=p[0], max_iter=2000)
    return RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)


def score_of(m, X):
    if hasattr(m, 'decision_function'):
        return m.decision_function(X)
    return m.predict_proba(X)[:, 1]


def tune(name, X, y, g):
    if len(GRID[name]) == 1:
        return GRID[name][0]
    splits = list(GroupKFold(5).split(X, y, g))
    best, bp = -1.0, None
    for p in GRID[name]:
        sc = []
        for tr, va in splits:
            Xt, yt, _ = smote(X[tr], y[tr], g[tr], seed=0)
            m = make_clf(name, p).fit(Xt, yt)
            sc.append(f1_score(y[va], m.predict(X[va]), average='macro'))
        if np.mean(sc) > best:
            best, bp = np.mean(sc), p
    return bp


rows = []
for mode in ['raw_F4', 'motion_residualized_F4']:
    for s in np.unique(G):
        tr, te = np.where(G != s)[0], np.where(G == s)[0]
        X_raw = df0[F4].values.astype(float)
        imp = SimpleImputer(strategy='median').fit(X_raw[tr])
        X_imp = imp.transform(X_raw)
        if mode == 'motion_residualized_F4':
            reg = LinearRegression().fit(M[tr], X_imp[tr])
            X_use = X_imp - reg.predict(M)
        else:
            X_use = X_imp
        sc = StandardScaler().fit(X_use[tr])
        Xtr0, Xte = sc.transform(X_use[tr]), sc.transform(X_use[te])
        Xtr, ytr, _ = smote(Xtr0, Y[tr], G[tr], seed=0)
        for clf in ['SVM', 'KNN', 'RF', 'LR']:
            p = tune(clf, Xtr0, Y[tr], G[tr])
            m = make_clf(clf, p).fit(Xtr, ytr)
            pred = m.predict(Xte)
            rows.append({
                'mode': mode, 'subject': s, 'clf': clf,
                'acc': accuracy_score(Y[te], pred) * 100,
                'f1': f1_score(Y[te], pred, average='macro') * 100,
                'rec': recall_score(Y[te], pred, zero_division=0) * 100,
                'prec': precision_score(Y[te], pred, zero_division=0) * 100,
                'auc': roc_auc_score(Y[te], score_of(m, Xte)),
            })

res = pd.DataFrame(rows)
res.to_csv('motion_residualized_f4.csv', index=False)
print(res.groupby(['mode', 'clf'])[['acc', 'f1', 'rec', 'prec', 'auc']].mean().round(2).to_string())
print('\nMean across classifiers:')
print(res.groupby('mode')[['acc', 'f1', 'rec', 'prec', 'auc']].mean().round(2).to_string())
