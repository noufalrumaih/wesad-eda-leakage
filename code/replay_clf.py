"""Classifier robustness of the design-pattern replays (Table S2).

Re-runs the Table 7 replays with SVM (RBF, C=1, gamma='scale') and fills the RF cells
missing from replay_results_all.csv. Same records, splits, seeds and scaling rules as
replay.py / replay_r1b.py; only the classifier changes.

- Window-level replays (ref, R1 10-s, R2, R3, R4, R5): SVM added (RF already in Table 7 file).
- R3 forward selection: SVM added; RF not run (nested selection = ~25,000 forest fits).
- Sample-level replays (R1 0.25-s, R1b): RF with 100 trees and 3 seeds; SVM not run
  (RBF SVM on ~130,000 records per fold is not feasible here).
Output: replay_results_clf.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import replay as R
from replay import F1, F4, short_records, fwd

out = []


def make(name, seed=0):
    if name == 'SVM':
        return SVC(kernel='rbf', C=1.0, gamma='scale')
    if name == 'RF100':
        return RandomForestClassifier(100, n_jobs=-1, random_state=seed)
    return R.clf(name, seed)


def fit_eval(name, Xtr, ytr, Xte, yte, scale=True, seed=0):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    p = make(name, seed).fit(Xtr, ytr).predict(Xte)
    return accuracy_score(yte, p), f1_score(yte, p, average='macro')


def loso(X, y, g, name, scale=True):
    r = [fit_eval(name, X[g != s], y[g != s], X[g == s], y[g == s], scale) for s in np.unique(g)]
    return tuple(np.mean(r, 0))


def rand(X, y, name, test=0.2, scale=True, seeds=range(10)):
    r = []
    for sd in seeds:
        tr, te = train_test_split(np.arange(len(y)), test_size=test, stratify=y, random_state=sd)
        r.append(fit_eval(name, X[tr], y[tr], X[te], y[te], scale, sd))
    return tuple(np.mean(r, 0))


def add(rep, design, fset, name, res):
    out.append(dict(replay=rep, design=design, features=fset, clf=name.replace('RF100', 'RF'),
                    acc=round(100 * res[0], 1), macro_f1=round(100 * res[1], 1)))
    print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(OUT, index=False)


if __name__ == '__main__':
    which = sys.argv[1:] or ['win', 'R3', 'samp']
    OUT = 'replay_results_clf' + ('_' + '_'.join(sys.argv[1:]) if sys.argv[1:] else '') + '.csv'
    W = pd.read_csv('windows_ov0.csv')
    W[F4] = W[F4].fillna(W[F4].median())
    y, g = W.y.values, W.subject.values
    c = 'SVM'

    if 'win' in which:
        for fs, cols in [('F1', F1), ('F4', F4)]:
            add('ref', 'clean LOSO (P8)', fs, c, loso(W[cols].values, y, g, c))
        X, yy, gg = short_records(10)
        add('R1', '10-s windows, random 80:20', 'F1', c, rand(X, yy, c))
        add('R1', '10-s windows, LOSO', 'F1', c, loso(X, yy, gg, c))
        for fs, cols in [('F1', F1), ('F4', F4)]:
            X = W[cols].values.astype(float).copy()
            for s in np.unique(g):
                m = g == s
                lo, hi = X[m].min(0), X[m].max(0)
                X[m] = (X[m] - lo) / np.where(hi > lo, hi - lo, 1)
            add('R2', 'per-participant min-max (whole session), LOSO', fs, c, loso(X, y, g, c, scale=False))
        m = W.cond.values != 'Fun'
        for fs, cols in [('F1', F1), ('F4', F4)]:
            add('R4', 'stress vs. baseline only, LOSO', fs, c, loso(W[cols].values[m], y[m], g[m], c))
        for fs, cols in [('F1', F1), ('F4', F4)]:
            r = [rand(W[cols].values[g == s], y[g == s], c) for s in np.unique(g)]
            add('R5', 'within-person, random 80:20 per participant', fs, c, tuple(np.mean(r, 0)))

    if 'R3' in which:
        X = W[F4].values.astype(float)
        sc_fn = lambda Xs, yy, gg: loso(Xs, yy, gg, c)[0]
        sub, _ = fwd(X, y, g, sc_fn, F4)
        add('R3', f'forward selection on test folds ({len(sub)} features)', 'F4', c, loso(X[:, sub], y, g, c))
        r = []
        for s in np.unique(g):
            te = g == s
            sub_s, _ = fwd(X[~te], y[~te], g[~te], sc_fn, F4)
            r.append(fit_eval(c, X[~te][:, sub_s], y[~te], X[te][:, sub_s], y[te]))
        add('R3', 'nested forward selection, LOSO', 'F4', c, tuple(np.mean(r, 0)))

    if 'samp' in which:
        c = 'RF100'
        X, yy, gg = short_records(0.25)
        add('R1', 'single 0.25-s samples, LOSO', 'EDA value', c, loso(X, yy, gg, c))
        from prep import SUBS, quest, load, OFF, COND
        rows = []
        for s in SUBS:
            eda, tmp, bvp = load(s, 'EDA'), load(s, 'TEMP'), load(s, 'BVP')
            n = min(len(eda), len(tmp), len(bvp) // 16)
            bv = bvp[:n * 16].reshape(n, 16).mean(1)
            for cond, a, b in quest(s):
                if cond not in COND:
                    continue
                i0, i1 = int(round((OFF[s]['xcorr'] + a) * 4)), int(round((OFF[s]['xcorr'] + b) * 4))
                for i in range(i0, min(i1, n)):
                    rows.append((s, COND[cond], eda[i], tmp[i], bv[i]))
        d = pd.DataFrame(rows, columns=['s', 'y', 'eda', 'temp', 'bvp'])
        X, yy, gg = d[['eda', 'temp', 'bvp']].values, d.y.values, d.s.values
        add('R1b', 'samples EDA+TEMP+BVP, random 80:20', 'EDA+TEMP+BVP samples', c, rand(X, yy, c, seeds=range(3)))
        add('R1b', 'samples EDA+TEMP+BVP, LOSO', 'EDA+TEMP+BVP samples', c, loso(X, yy, gg, c))
        r = []
        for s in np.unique(gg):
            m = gg == s
            for sd in range(3):
                tr, te = train_test_split(np.where(m)[0], test_size=0.4, stratify=yy[m], random_state=sd)
                r.append(fit_eval(c, X[tr], yy[tr], X[te], yy[te], seed=sd))
        add('R1b', 'samples EDA+TEMP+BVP, within-person random 60:40', 'EDA+TEMP+BVP samples', c, tuple(np.mean(r, 0)))
