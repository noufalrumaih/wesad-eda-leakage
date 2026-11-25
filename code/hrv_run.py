# P8 (LOSO, train-only prep, no overlap) with the cleaned heart-rate features.
import sys
sys.argv = ['run.py', 'ov0']
src = open('run.py').read().split('rows, imps = [], []')[0]
exec(src)
from sklearn.impute import SimpleImputer
h = pd.read_csv('windows_ov0_hrv.csv'); assert (h.t.values == df.t.values).all()
SETS = {'F3': F3, 'F4': F4, 'F3+HR': F3 + ['hr_mean'], 'F3+HRc': F3 + ['hr_mean_c'],
        'F4c': F3 + ['hr_mean_c', 'sdnn_c', 'rmssd_c'], 'ACC only': ['acc_sd'], 'F4c+ACC': F3 + ['hr_mean_c', 'sdnn_c', 'rmssd_c', 'acc_sd']}
rows = []
for s in np.unique(G):
    tr, te = np.where(G != s)[0], np.where(G == s)[0]
    for name, cols in SETS.items():
        X = h[cols].values.astype(float)
        imp = SimpleImputer(strategy='median').fit(X[tr]); X = imp.transform(X)
        sc = StandardScaler().fit(X[tr]); Xtr0, Xte = sc.transform(X[tr]), sc.transform(X[te])
        Xtr, ytr, _ = smote(Xtr0, Y[tr], G[tr], seed=0)
        for clf in ['SVM', 'KNN', 'RF', 'LR']:
            p = tune(clf, Xtr0, Y[tr], G[tr], True, True)
            m = make(clf, p).fit(Xtr, ytr)
            r = dict(fold=s, fset=name, clf=clf); r.update(metrics(Y[te], m.predict(Xte), score_of(m, Xte))); rows.append(r)
    print(s, flush=True)
R = pd.DataFrame(rows); R.to_csv('hrv_results_ov0.csv', index=False)
print((R.groupby(['fset', 'clf']).f1.mean() * 100).round(1).unstack().to_string())
print((R.groupby('fset')[['f1', 'acc', 'rec_stress']].mean() * 100).round(1).to_string())
