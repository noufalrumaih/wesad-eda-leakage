"""Design-pattern replays: re-run our wrist-EDA pipeline once per design choice found
in the audit of high-accuracy WESAD studies, and compare it with the clean LOSO result.

R1  sample-level / short-window records with a random split (Indikawati; Almadhor; Hasan)
R2  per-participant min-max over the whole session, incl. the test participant (Hosseini)
R3  forward feature selection judged on the test folds vs. nested selection (Hosseini; Hasan)
R4  easier task: stress vs. baseline only, amusement dropped (Hosseini; Sah)
R5  within-person models: random split inside each participant (Indikawati; Hasan)

Classifiers: KNN (k=5) and RF (300 trees). Scaling is fitted on training data unless the
replayed design says otherwise. Output: replay_results.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from prep import SUBS, quest, load, OFF, FS_EDA, COND

F1 = ['mean', 'std', 'min', 'max', 'ptp']
F3 = F1 + ['slope', 'd1_mean_abs', 'd1_std', 'tonic_mean', 'phasic_std', 'scr_count', 'scr_amp_mean']
F4 = F3 + ['hr_mean', 'sdnn', 'rmssd']
SEEDS = range(10)
out = []


def clf(name, seed=0):
    if name == 'KNN':
        return KNeighborsClassifier(5)
    return RandomForestClassifier(300, n_jobs=-1, random_state=seed)


def fit_eval(name, Xtr, ytr, Xte, yte, scale=True, seed=0):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = clf(name, seed).fit(Xtr, ytr)
    p = m.predict(Xte)
    return accuracy_score(yte, p), f1_score(yte, p, average='macro')


def loso(X, y, g, name, scale=True):
    a, f = [], []
    for s in np.unique(g):
        te = g == s
        r = fit_eval(name, X[~te], y[~te], X[te], y[te], scale)
        a.append(r[0]); f.append(r[1])
    return np.mean(a), np.mean(f)


def rand(X, y, name, test=0.2, scale=True):
    a, f = [], []
    for sd in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=test, stratify=y, random_state=sd)
        r = fit_eval(name, X[tr], y[tr], X[te], y[te], scale, sd)
        a.append(r[0]); f.append(r[1])
    return np.mean(a), np.mean(f)


def add(rep, design, fset, name, res):
    out.append(dict(replay=rep, design=design, features=fset, clf=name,
                    acc=round(100 * res[0], 1), macro_f1=round(100 * res[1], 1)))
    print(out[-1], flush=True)


def short_records(sec):
    """Non-overlapping EDA records of `sec` seconds (0.25 = single samples) with F1 stats."""
    lp = butter(4, 1.0, 'low', fs=FS_EDA, output='sos')
    rows = []
    n = max(1, int(round(sec * FS_EDA)))
    for s in SUBS:
        eda = sosfiltfilt(lp, load(s, 'EDA'))
        for cond, a, b in quest(s):
            if cond not in COND:
                continue
            i0, i1 = int(round((OFF[s]['xcorr'] + a) * FS_EDA)), int(round((OFF[s]['xcorr'] + b) * FS_EDA))
            seg = eda[i0:i1]
            k = len(seg) // n
            w = seg[:k * n].reshape(k, n)
            st = np.c_[w.mean(1), w.std(1), w.min(1), w.max(1), np.ptp(w, 1)] if n > 1 else w
            for r in st:
                rows.append((s, COND[cond], *r))
    d = pd.DataFrame(rows)
    return d.iloc[:, 2:].values, d[1].values, d[0].values


def fwd(X, y, g, score_fn, cols):
    """Greedy forward selection; returns best subset and its score."""
    sel, best, best_sub = [], -1, None
    left = list(range(len(cols)))
    while left:
        sc = [(score_fn(X[:, sel + [j]], y, g), j) for j in left]
        s, j = max(sc)
        sel.append(j); left.remove(j)
        if s > best:
            best, best_sub = s, list(sel)
    return best_sub, best



if __name__ == '__main__':
    W = pd.read_csv('windows_ov0.csv')
    W[F4] = W[F4].fillna(W[F4].median())   # few windows without HR
    y, g = W.y.values, W.subject.values
    which = sys.argv[1:] or ['R1', 'R2', 'R3', 'R4', 'R5']

    # reference: clean LOSO, 60-s windows, no overlap
    for fs, cols in [('F1', F1), ('F4', F4)]:
        for c in ['KNN', 'RF']:
            add('ref', 'clean LOSO (P8)', fs, c, loso(W[cols].values, y, g, c))

    if 'R1' in which:
        for sec in [0.25, 10]:
            X, yy, gg = short_records(sec)
            lab = 'single 0.25-s samples' if sec == 0.25 else '10-s windows'
            for c in ['KNN', 'RF']:
                add('R1', f'{lab}, random 80:20', 'EDA value' if sec == 0.25 else 'F1', c, rand(X, yy, c))
                add('R1', f'{lab}, LOSO', 'EDA value' if sec == 0.25 else 'F1', c, loso(X, yy, gg, c))

    if 'R2' in which:
        for fs, cols in [('F1', F1), ('F4', F4)]:
            X = W[cols].values.astype(float).copy()
            for s in np.unique(g):
                m = g == s
                lo, hi = X[m].min(0), X[m].max(0)
                X[m] = (X[m] - lo) / np.where(hi > lo, hi - lo, 1)
            for c in ['KNN', 'RF']:
                add('R2', 'per-participant min-max (whole session), LOSO', fs, c, loso(X, y, g, c, scale=False))


    if 'R3' in which:
        X = W[F4].values.astype(float)
        acc_loso = lambda Xs, yy, gg: loso(Xs, yy, gg, 'KNN')[0]
        sub, sc = fwd(X, y, g, acc_loso, F4)       # chosen on the same LOSO test folds
        res = loso(X[:, sub], y, g, 'KNN')
        add('R3', f'forward selection on test folds ({len(sub)} features)', 'F4', 'KNN', res)
        a, f = [], []
        for s in np.unique(g):                       # nested: selection inside training participants
            te = g == s
            sub_s, _ = fwd(X[~te], y[~te], g[~te], acc_loso, F4)
            r = fit_eval('KNN', X[~te][:, sub_s], y[~te], X[te][:, sub_s], y[te])
            a.append(r[0]); f.append(r[1])
        add('R3', 'nested forward selection, LOSO', 'F4', 'KNN', (np.mean(a), np.mean(f)))

    if 'R4' in which:
        m = W.cond.values != 'Fun'
        for fs, cols in [('F1', F1), ('F4', F4)]:
            for c in ['KNN', 'RF']:
                add('R4', 'stress vs. baseline only, LOSO', fs, c, loso(W[cols].values[m], y[m], g[m], c))

    if 'R5' in which:
        for fs, cols in [('F1', F1), ('F4', F4)]:
            for c in ['KNN', 'RF']:
                a, f = [], []
                for s in np.unique(g):
                    m = g == s
                    r = rand(W[cols].values[m], y[m], c)
                    a.append(r[0]); f.append(r[1])
                add('R5', 'within-person, random 80:20 per participant', fs, c, (np.mean(a), np.mean(f)))

    pd.DataFrame(out).to_csv('replay_results' + ('_' + '_'.join(sys.argv[1:]) if sys.argv[1:] else '') + '.csv', index=False)
