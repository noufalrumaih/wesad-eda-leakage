# Sensitivity of the clean protocol P8 (LOSO, training-only scaling and SMOTE, no overlap) to the condition
# boundaries: rerun P8 for F1, F3 and F4 with all windows and with only the windows that lie completely
# inside the official WESAD labels (label_check_windows.csv from label_check.py).
# Run from the working folder after label_check.py. Writes boundary_sens.csv (per fold).
import sys
import numpy as np, pandas as pd
sys.argv = ['run.py', 'ov0']
exec(open('run.py').read().split('rows, imps = [], []')[0])   # data, feature lists and helpers of run.py
lc = pd.read_csv('label_check_windows.csv'); lc = lc[lc.overlap == 'ov0']
assert (lc.subject.values == df.subject.values).all() and np.allclose(lc.t.values, df.t.values)
ok = (lc.frac_official == 1).values
print('windows fully inside official labels:', int(ok.sum()), 'of', len(ok),
      '; dropped by condition:', df[~ok].cond.value_counts().to_dict())
rows = []
for keep_name, keep in [('all', np.ones(len(df), bool)), ('official_only', ok)]:
    Yk, Gk = Y[keep], G[keep]
    for s in np.unique(Gk):
        tr, te = np.where(Gk != s)[0], np.where(Gk == s)[0]
        for fs, cols in [('F1', F1), ('F3', F3), ('F4', F4)]:
            X = df[cols].values[keep]
            sc = StandardScaler().fit(X[tr]); Xtr0, Xte = sc.transform(X[tr]), sc.transform(X[te])
            Xtr, ytr, _ = smote(Xtr0, Yk[tr], Gk[tr], seed=0)
            for clf in ['SVM', 'KNN', 'RF', 'LR']:
                p = tune(clf, Xtr0, Yk[tr], Gk[tr], True, True)
                m = make(clf, p).fit(Xtr, ytr)
                r = dict(windows=keep_name, fold=s, fset=fs, clf=clf)
                r.update(metrics(Yk[te], m.predict(Xte), score_of(m, Xte))); rows.append(r)
R = pd.DataFrame(rows); R.to_csv('boundary_sens.csv', index=False)
T = (R.groupby(['windows', 'fset', 'clf']).f1.mean() * 100).unstack('clf')
print('macro-F1 (%):'); print(T.round(1).to_string())
print('difference official_only - all:'); print((T.loc['official_only'] - T.loc['all']).round(1).to_string())
