# Per-window predictions under the clean protocol (LOSO, train-only prep, no overlap), so that
# metrics can be recomputed on subsets of windows, pooled, or with other thresholds.
#   python winpred.py p8    -> all windows, no normalization (= P8)
#   python winpred.py late  -> settled-calibration windows removed; none vs calib
import sys, time
import numpy as np, pandas as pd
MODE = sys.argv[1]
sys.argv = ['run.py', 'ov0']
src = open('run.py').read().split('rows, imps = [], []')[0]
exec(src)
CAL = 300
bend = df[df.cond == 'Base'].groupby('subject').t.max() + 60
is_cal = ((df.cond == 'Base') & (df.t >= df.subject.map(bend) - CAL)).values
keep = np.ones(len(df), bool) if MODE == 'p8' else ~is_cal
hows = ['none'] if MODE == 'p8' else ['none', 'calib']

def normalize(X, how):
    X = X.astype(float).copy()
    if how == 'calib':
        for s in np.unique(G):
            m = G == s; X[m] -= X[m & is_cal].mean(0)
    return X
def raw_norm(how):
    R = RAW.astype(float).copy()
    if how == 'calib':
        for s in np.unique(G):
            m = G == s; R[m] -= R[m & is_cal].mean()
    return R

idx = np.where(keep)[0]; Yk, Gk = Y[keep], G[keep]
out, t0 = [], time.time()
for how in hows:
    Rn = raw_norm(how)[keep]
    base = {fs: normalize(df[cols].values, how)[keep] for fs, cols in [('F1', F1), ('F3', F3), ('F4', F4)]}
    for s in np.unique(Gk):
        tr, te = np.where(Gk != s)[0], np.where(Gk == s)[0]
        ae, lo, hi = fit_ae(Rn[tr])
        feats = dict(base); feats['F2_cleanAE'] = encode(ae, lo, hi, Rn)
        for fset, X in feats.items():
            sc = StandardScaler().fit(X[tr])
            Xtr0, ytr0, gtr0 = sc.transform(X[tr]), Yk[tr], Gk[tr]
            Xte = sc.transform(X[te])
            Xtr, ytr, _ = smote(Xtr0, ytr0, gtr0, seed=0)
            for clf in ['SVM', 'KNN', 'RF', 'LR']:
                p = tune(clf, Xtr0, ytr0, gtr0, True, True)
                m = make(clf, p).fit(Xtr, ytr)
                out.append(pd.DataFrame(dict(norm=how, fset=fset, clf=clf, subject=s, idx=idx[te],
                                             y=Yk[te], pred=m.predict(Xte), score=score_of(m, Xte))))
        print(MODE, how, s, f'{time.time() - t0:.0f}s', flush=True)
pd.concat(out).to_csv(f'winpred_{MODE}.csv', index=False)
print('done')
