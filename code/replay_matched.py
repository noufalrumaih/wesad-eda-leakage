"""Replays on the task of each study, and replays for the studies that replay.py does not cover.

As in replay.py / replay_clf.py: KNN (k=5), RF (300 trees) and SVM (RBF, C=1) without tuning;
reference = the same records, task and classifier under LOSO with training-only scaling.

R6  Hosseini et al. [7]      stress vs. baseline (amusement removed), 60 s windows with a short shift,
                             per-participant min-max over the whole session (test participant included), LOSO
R7  Almadhor et al. [11]     multi-class, single 0.25 s samples of wrist EDA, TEMP, BVP and ACC;
                             min-max scaling and SMOTE on all records before a random 75:25 split
R7b Indikawati & Winiarti [29] four classes, single samples of EDA, TEMP and BVP, one model per
                             participant with a random 60:40 split
R8  Li & Liu [10]            stress vs. non-stress, 60 s windows with EDA, heart-rate and temperature
                             features, without / with accelerometer features, random 70:30 split
R9  Ali et al. [30]          heart-rate (BVP) features only; segment length and model variant chosen by
                             the LOSO test results vs. chosen by nested LOSO inside the training participants

Needs offsets.json, windows_ov0.csv, windows_ov0_ext.csv and WESAD_DIR.
    python replay_matched.py                    # all
    python replay_matched.py R6 R9              # some
    python replay_matched.py R6 --stride 0.25   # shift as in Hosseini et al. (slow; default 1 s)
Output: replay_results_matched.csv (same columns as replay_results_all.csv)
Classes for R7/R7b are in CLASSES (five classes in Almadhor et al., four in Indikawati & Winiarti).
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import prep
from prep import SUBS, quest, load, OFF, D

F1 = ['mean', 'std', 'min', 'max', 'ptp']
F3 = F1 + ['slope', 'd1_mean_abs', 'd1_std', 'tonic_mean', 'phasic_std', 'scr_count', 'scr_amp_mean']
F4 = F3 + ['hr_mean', 'sdnn', 'rmssd']
HR = ['hr_mean', 'sdnn', 'rmssd']
TEMP = ['temp_mean', 'temp_std', 'temp_slope', 'temp_ptp']

# condition in SX_quest.csv -> class ('Medi' = Medi 1 and Medi 2 together)
CLASSES = {
    'almadhor': {'Base': 0, 'TSST': 1, 'Fun': 2, 'Medi 1': 3, 'Medi 2': 4},
    'indikawati': {'Base': 0, 'TSST': 1, 'Fun': 2, 'Medi': 3},
}
which = [a for a in sys.argv[1:] if a.startswith('R')] or ['R6', 'R7', 'R7b', 'R8', 'R9']
STRIDE = float(sys.argv[sys.argv.index('--stride') + 1]) if '--stride' in sys.argv else 1.0
OUT = 'replay_results_matched.csv'
out = []
t0 = time.time()


def make(name, seed=0):
    if name == 'KNN':
        return KNeighborsClassifier(5, n_jobs=-1)
    if name == 'RF':
        return RandomForestClassifier(300, n_jobs=-1, random_state=seed)
    if name == 'SVM':
        return SVC(kernel='rbf', C=1.0, gamma='scale')
    raise ValueError(name)


def fit_eval(name, Xtr, ytr, Xte, yte, scale=True, seed=0, model=None):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = (model if model is not None else make(name, seed)).fit(Xtr, ytr)
    p = m.predict(Xte)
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
    out.append(dict(replay=rep, design=design, features=fset, clf=name,
                    acc=round(100 * res[0], 1), macro_f1=round(100 * res[1], 1)))
    print(out[-1], f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(out).to_csv(OUT, index=False)


def label_of(cond, scheme):
    m = CLASSES[scheme]
    if cond in m:
        return m[cond]
    if cond.startswith('Medi') and 'Medi' in m:
        return m['Medi']
    return None


def load_acc_mag(s):
    a = pd.read_csv(f'{D}/{s}/{s}_E4_Data/ACC.csv', header=None, skiprows=2).values[:, :3].astype(float) / 64.0
    return np.sqrt((a ** 2).sum(1))                                  # g, 32 Hz


def temp_clean(s):
    x = load(s, 'TEMP')
    x[(x < 20) | (x > 40)] = np.nan
    return pd.Series(x).interpolate(limit_direction='both').values


def smote_nn(X, y, k=5, seed=0):
    # multi-class SMOTE with a tree search (too many records for the distance matrix in run.py)
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(y, return_counts=True)
    Xs, ys = [X], [y]
    for c, n in zip(cls, cnt):
        need = cnt.max() - n
        if need <= 0:
            continue
        Xc = X[y == c]
        nn = NearestNeighbors(n_neighbors=min(k, len(Xc) - 1) + 1).fit(Xc).kneighbors(Xc, return_distance=False)[:, 1:]
        base = rng.integers(0, len(Xc), need)
        nb = nn[base, rng.integers(0, nn.shape[1], need)]
        Xs.append(Xc[base] + rng.random((need, 1)) * (Xc[nb] - Xc[base]))
        ys.append(np.full(need, c))
    return np.vstack(Xs), np.concatenate(ys)


def sample_records(scheme, with_acc):
    # single 0.25 s samples: EDA, TEMP, BVP (mean to 4 Hz) and optionally ACC magnitude
    rows = []
    for s in SUBS:
        eda, tmp, bvp = load(s, 'EDA'), temp_clean(s), load(s, 'BVP')
        n = min(len(eda), len(tmp), len(bvp) // 16)
        cols = [eda[:n], tmp[:n], bvp[:n * 16].reshape(n, 16).mean(1)]
        if with_acc:
            acc = load_acc_mag(s)
            n = min(n, len(acc) // 8)
            cols = [c[:n] for c in cols] + [acc[:n * 8].reshape(n, 8).mean(1)]
        M = np.c_[tuple(cols)]
        for cond, a, b in quest(s):
            lab = label_of(cond, scheme)
            if lab is None:
                continue
            i0, i1 = int(round((OFF[s]['xcorr'] + a) * 4)), int(round((OFF[s]['xcorr'] + b) * 4))
            for i in range(max(i0, 0), min(i1, n)):
                rows.append((s, lab, *M[i]))
    d = pd.DataFrame(rows)
    return d.iloc[:, 2:].values.astype(float), d[1].values.astype(int), d[0].values


# R6
if 'R6' in which:
    df, _ = prep.build(STRIDE)
    df = df[df.cond.isin(['Base', 'TSST'])].reset_index(drop=True)
    df[F4] = df[F4].fillna(df[F4].median())
    y, g = df.y.values, df.subject.values
    print('R6 windows', len(y), 'stress', int(y.sum()), flush=True)
    for fs, cols in [('F1', F1), ('F4', F4)]:
        X = df[cols].values.astype(float)
        Xn = X.copy()
        for s in np.unique(g):
            m = g == s
            lo, hi = X[m].min(0), X[m].max(0)
            Xn[m] = (X[m] - lo) / np.where(hi > lo, hi - lo, 1)
        for c in ['KNN', 'RF', 'SVM']:
            add('R6', f'stress vs. baseline, 60 s windows shifted by {STRIDE:g} s, LOSO', fs, c, loso(X, y, g, c))
            add('R6', f'stress vs. baseline, 60 s windows shifted by {STRIDE:g} s, '
                      'whole-session min-max incl. test participant, LOSO', fs, c, loso(Xn, y, g, c, scale=False))

# R7
if 'R7' in which:
    X, y, g = sample_records('almadhor', with_acc=True)
    k = len(np.unique(y))
    print('R7 records', len(y), 'classes', k, np.bincount(y).tolist(), flush=True)
    feat = f'samples EDA+TEMP+BVP+ACC, {k} classes'
    # replayed design: min-max on all records, SMOTE on all records, then random 75:25 split
    Xm = MinMaxScaler().fit_transform(X)
    Xa, ya = smote_nn(Xm, y)
    r = []
    for sd in range(3):
        tr, te = train_test_split(np.arange(len(ya)), test_size=0.25, stratify=ya, random_state=sd)
        r.append(fit_eval('KNN', Xa[tr], ya[tr], Xa[te], ya[te], scale=False, seed=sd))
    add('R7', 'min-max + SMOTE on all records, random 75:25', feat, 'KNN', tuple(np.mean(r, 0)))
    add('R7', 'random 75:25 (scaling on training part, no SMOTE)', feat, 'KNN', rand(X, y, 'KNN', test=0.25, seeds=range(3)))
    add('R7', 'LOSO', feat, 'KNN', loso(X, y, g, 'KNN'))

# R7b
if 'R7b' in which:
    X, y, g = sample_records('indikawati', with_acc=False)
    k = len(np.unique(y))
    print('R7b records', len(y), 'classes', k, np.bincount(y).tolist(), flush=True)
    feat = f'samples EDA+TEMP+BVP, {k} classes'
    a = []
    for s in np.unique(g):
        m = np.where(g == s)[0]
        for sd in range(3):
            tr, te = train_test_split(m, test_size=0.4, stratify=y[m], random_state=sd)
            a.append(fit_eval('KNN', X[tr], y[tr], X[te], y[te], seed=sd))
    add('R7b', 'within-person random 60:40', feat, 'KNN', tuple(np.mean(a, 0)))
    add('R7b', 'LOSO', feat, 'KNN', loso(X, y, g, 'KNN'))

# R8
if 'R8' in which:
    df = pd.read_csv('windows_ov0_ext.csv')
    df[F4] = df[F4].fillna(df[F4].median())
    acc = {s: load_acc_mag(s) for s in SUBS}
    am, asd = [], []
    for _, r in df.iterrows():
        w = acc[r.subject][int(round(r.t * 32)):int(round(r.t * 32)) + 60 * 32]
        am.append(w.mean()); asd.append(w.std())
    df['acc_mean'], df['acc_std'] = am, asd
    y, g = df.y.values, df.subject.values
    for fs, cols in [('F4+TEMP', F4 + TEMP), ('F4+TEMP+ACC', F4 + TEMP + ['acc_mean', 'acc_std'])]:
        X = df[cols].values.astype(float)
        for c in ['KNN', 'RF', 'SVM']:
            add('R8', '60 s windows, random 70:30', fs, c, rand(X, y, c, test=0.3))
            add('R8', '60 s windows, LOSO', fs, c, loso(X, y, g, c))

# R9
if 'R9' in which:
    VARIANTS = [('KNN', k) for k in [1, 3, 5, 9, 15]] + [('SVM', C) for C in [0.1, 1, 10]] + [('RF', None)]

    def model_of(v):
        if v[0] == 'KNN':
            return KNeighborsClassifier(v[1], n_jobs=-1)
        if v[0] == 'SVM':
            return SVC(kernel='rbf', C=v[1], gamma='scale')
        return RandomForestClassifier(300, n_jobs=-1, random_state=0)

    data = {}
    for L in [30, 45, 60, 90]:
        prep.WIN = L
        d, _ = prep.build(L)                          # non-overlapping segments of L seconds
        d[HR] = d[HR].fillna(d[HR].median())
        data[L] = (d[HR].values.astype(float), d.y.values, d.subject.values)
        print('R9 segment', L, 's:', len(d), 'windows', flush=True)
    prep.WIN = 60

    def loso_acc(X, y, g, v, subs):
        return np.mean([fit_eval(None, X[(g != s) & np.isin(g, subs)], y[(g != s) & np.isin(g, subs)],
                                 X[g == s], y[g == s], model=model_of(v))[0] for s in subs])

    # (a) selection on the LOSO test results, as reported
    table = {(L, v): loso_acc(*data[L], v, SUBS) for L in data for v in VARIANTS}
    (Lb, vb), best = max(table.items(), key=lambda kv: kv[1])
    X, y, g = data[Lb]
    res = tuple(np.mean([fit_eval(None, X[g != s], y[g != s], X[g == s], y[g == s], model=model_of(vb))
                         for s in SUBS], 0))
    add('R9', f'segment length and model chosen on LOSO test results ({Lb} s, {vb[0]} {vb[1]})', 'HR', 'selected', res)
    # (b) nested: choose inside the 14 training participants of each outer fold
    r = []
    for s in SUBS:
        inner = [u for u in SUBS if u != s]
        sel = max(((L, v) for L in data for v in VARIANTS), key=lambda lv: loso_acc(*data[lv[0]], lv[1], inner))
        X, y, g = data[sel[0]]
        r.append(fit_eval(None, X[g != s], y[g != s], X[g == s], y[g == s], model=model_of(sel[1])))
        print('R9 nested', s, sel, flush=True)
    add('R9', 'segment length and model chosen by nested LOSO', 'HR', 'selected', tuple(np.mean(r, 0)))

print('done', f'{time.time() - t0:.0f}s')
