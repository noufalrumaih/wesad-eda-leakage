# Sanity check: recompute precision with precision_score for a few pipelines and compare.
import sys; sys.argv = ['x', 'ov0']
src = open('ext_run.py').read().split('rows, imps = [], []\nt0')[0]; exec(src)
from sklearn.metrics import precision_score
d = pd.read_csv('ext_results_ov0_prf.csv'); d = d[d.norm == 'P8']
out = []
for fs in ['F4', 'F4+T']:
    X = df[FS[fs]].values
    for s in np.unique(G):
        tr, te = np.where(G != s)[0], np.where(G == s)[0]
        sc = StandardScaler().fit(X[tr]); Xtr0, Xte = sc.transform(X[tr]), sc.transform(X[te])
        Xtr, ytr, _ = smote(Xtr0, Y[tr], G[tr], seed=0)
        for clf in ['KNN', 'LR', 'SVM']:
            p = tune(clf, Xtr0, Y[tr], G[tr], True, True)
            yp = make(clf, p).fit(Xtr, ytr).predict(Xte)
            direct = precision_score(Y[te], yp, zero_division=0)
            row = d[(d.fset == fs) & (d.clf == clf) & (d.fold == s)].iloc[0]
            out.append((fs, clf, s, direct, 0 if np.isnan(row.prec_stress) else row.prec_stress))
o = pd.DataFrame(out, columns=['fset', 'clf', 'subject', 'direct', 'derived'])
print('folds checked:', len(o), ' max abs difference:', float((o.direct - o.derived).abs().max()))
print((o.groupby(['fset', 'clf'])[['direct', 'derived']].mean() * 100).round(2).to_string())
