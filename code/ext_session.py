# Session z-score for F4+T with the 4 original classifiers (needed for the normalization figure).
import sys; sys.argv = ['x', 'ov0']
src = open('ext_run.py').read().split('rows, imps = [], []\nt0')[0]; exec(src)
rows = []; keep = ~is_cal; Yk, Gk = Y[keep], G[keep]
X = normalize(df[FS['F4+T']].values, 'session', keep)[keep]
for s in np.unique(Gk):
    tr, te = np.where(Gk != s)[0], np.where(Gk == s)[0]
    sc = StandardScaler().fit(X[tr]); Xtr0, Xte = sc.transform(X[tr]), sc.transform(X[te])
    Xtr, ytr, _ = smote(Xtr0, Yk[tr], Gk[tr], seed=0)
    for clf in ['SVM', 'KNN', 'RF', 'LR']:
        p = tune(clf, Xtr0, Yk[tr], Gk[tr], True, True); m = make(clf, p).fit(Xtr, ytr)
        r = dict(overlap='ov0', norm='session', fold=s, fset='F4+T', clf=clf, param=str(p), n_test=len(Yk[te]))
        r.update(metrics(Yk[te], m.predict(Xte), score_of(m, Xte))); rows.append(r)
pd.DataFrame(rows).to_csv('ext_session_ov0.csv', index=False)
e = pd.read_csv('ext_results_ov0.csv'); e = e[e.clf.isin(['SVM', 'KNN', 'RF', 'LR'])]
m = pd.concat([e, pd.DataFrame(rows)]).groupby(['fset', 'norm']).f1.mean().unstack() * 100
print(m.round(1).to_string())
