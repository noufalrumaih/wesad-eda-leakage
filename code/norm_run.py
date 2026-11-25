# Per-participant normalization, clean protocol only (LOSO, train-only scaling/SMOTE).
#   none    - as in run.py
#   calib   - subtract the participant's mean over a 5 min rest period (start of baseline,
#             or the last 5 min with "late"); those windows are dropped for every method
#   session - z-score with the participant's whole-session mean/SD (offline, upper reference)
# python norm_run.py ov0 [late]
import sys
import time
import numpy as np
import pandas as pd

src = open('run.py').read().split('rows, imps = [], []')[0]
exec(src)  # reuse data loading, smote, AE, models etc. from run.py

CAL = 300  # 5 min
LATE = len(sys.argv) > 2 and sys.argv[2] == 'late'
b = df[df.cond == 'Base'].groupby('subject').t
if LATE:  # last 5 min of baseline - signals have settled by then
    bend = b.max() + 60
    is_cal = ((df.cond == 'Base') & (df.t >= df.subject.map(bend) - CAL)).values
else:
    base0 = b.min()
    is_cal = ((df.cond == 'Base') & (df.t + 60 <= df.subject.map(base0) + CAL)).values
keep = ~is_cal
print(OV, 'calibration windows per subject:', int(is_cal.sum() / df.subject.nunique()),
      'evaluation windows:', int(keep.sum()), flush=True)


def normalize(X, how):
    X = X.astype(float).copy()
    if how == 'none':
        return X
    for s in np.unique(G):
        m = G == s
        if how == 'calib':
            X[m] -= X[m & is_cal].mean(0)
        else:
            sd = X[m].std(0)
            sd[sd == 0] = 1
            X[m] = (X[m] - X[m].mean(0)) / sd
    return X


def raw_norm(how):
    R = RAW.astype(float).copy()
    if how == 'none':
        return R
    for s in np.unique(G):
        m = G == s
        if how == 'calib':
            R[m] -= R[m & is_cal].mean()
        else:
            R[m] = (R[m] - R[m].mean()) / R[m].std()
    return R


rows = []
t0 = time.time()
Yk, Gk = Y[keep], G[keep]
for how in (['none', 'calib', 'session'] if LATE else ['none', 'calib', 'session']):
    Rn = raw_norm(how)[keep]
    base = {fs: normalize(df[cols].values, how)[keep]
            for fs, cols in [('F1', F1), ('F3', F3), ('F4', F4)]}
    for s in np.unique(Gk):
        tr, te = np.where(Gk != s)[0], np.where(Gk == s)[0]
        ae, lo, hi = fit_ae(Rn[tr])
        feats = dict(base)
        feats['F2_cleanAE'] = encode(ae, lo, hi, Rn)
        for fset, X in feats.items():
            sc = StandardScaler().fit(X[tr])
            Xtr0, ytr0, gtr0 = sc.transform(X[tr]), Yk[tr], Gk[tr]
            Xte, yte = sc.transform(X[te]), Yk[te]
            Xtr, ytr, _ = smote(Xtr0, ytr0, gtr0, seed=0)
            for clf in ['SVM', 'KNN', 'RF', 'LR']:
                p = tune(clf, Xtr0, ytr0, gtr0, True, True)
                m = make(clf, p).fit(Xtr, ytr)
                r = dict(overlap=OV, norm=how, fold=s, fset=fset, clf=clf, param=str(p),
                         n_test=len(yte))
                r.update(metrics(yte, m.predict(Xte), score_of(m, Xte)))
                rows.append(r)
        print(OV, how, s, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(f'norm_results_{OV}' + ('_late' if LATE else '') + '.csv', index=False)
print('done', time.time() - t0)
