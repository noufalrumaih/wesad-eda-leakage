# Second round of experiments (P8 only, no overlap): skin temperature, EDA bands, HGB and MLP.
# Feature sets F4, F4+T, F4+B, F4+T+B; norm = P8 (all windows), none / calib (late calibration
# windows removed). python ext_run.py ov0
import sys, time
import numpy as np, pandas as pd
src = open('run.py').read().split('rows, imps = [], []')[0]
exec(src)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

df = pd.read_csv(f'windows_{OV}_ext.csv'); Y = df.y.values; G = df.subject.values
TEMP = ['temp_mean', 'temp_std', 'temp_slope', 'temp_ptp']
BAND = ['eda_bp_vlf', 'eda_bp_lf', 'eda_bp_hf', 'eda_symp_frac']
FS = {'F4': F4, 'F4+T': F4 + TEMP, 'F4+B': F4 + BAND, 'F4+T+B': F4 + TEMP + BAND}

_make = make
def make(name, p):
    if name == 'HGB':
        return HistGradientBoostingClassifier(learning_rate=p[0], max_leaf_nodes=p[1], max_iter=200,
                                              random_state=0)
    if name == 'MLP':
        return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=p[0], max_iter=2000, random_state=0)
    return _make(name, p)
GRID['HGB'] = [(lr, l) for lr in [0.05, 0.1] for l in [7, 15]]
GRID['MLP'] = [(a,) for a in [1e-3, 1e-1, 1.0]]
CLFS = ['SVM', 'KNN', 'RF', 'LR', 'HGB', 'MLP']

# last 5 min of baseline = calibration period, removed from evaluation
CAL = 300
bend = df[df.cond == 'Base'].groupby('subject').t.max() + 60
is_cal = ((df.cond == 'Base') & (df.t >= df.subject.map(bend) - CAL)).values

def normalize(X, how, mask_all):
    X = X.astype(float).copy()
    if how == 'none': return X
    for s in np.unique(G):
        m = G == s
        if how == 'calib': X[m] -= X[m & is_cal].mean(0)
        else:
            sd = X[m].std(0); sd[sd == 0] = 1; X[m] = (X[m] - X[m].mean(0)) / sd
    return X

rows, imps = [], []
t0 = time.time()
t0 = time.time()
for how in ['P8', 'none', 'calib']:
    keep = np.ones(len(Y), bool) if how == 'P8' else ~is_cal
    Yk, Gk = Y[keep], G[keep]
    feats = {k: normalize(df[c].values, 'none' if how == 'P8' else how, keep)[keep] for k, c in FS.items()}
    for s in np.unique(Gk):
        tr, te = np.where(Gk != s)[0], np.where(Gk == s)[0]
        for fset, X in feats.items():
            sc = StandardScaler().fit(X[tr])
            Xtr0, ytr0, gtr0 = sc.transform(X[tr]), Yk[tr], Gk[tr]
            Xte, yte = sc.transform(X[te]), Yk[te]
            Xtr, ytr, _ = smote(Xtr0, ytr0, gtr0, seed=0)
            for clf in CLFS:
                p = tune(clf, Xtr0, ytr0, gtr0, True, True)
                m = make(clf, p).fit(Xtr, ytr)
                r = dict(overlap=OV, norm=how, fold=s, fset=fset, clf=clf, param=str(p), n_test=len(yte))
                r.update(metrics(yte, m.predict(Xte), score_of(m, Xte)))
                rows.append(r)
                if how == 'P8' and clf == 'RF' and fset == 'F4+T+B':
                    pi = permutation_importance(m, Xte, yte, scoring='f1_macro', n_repeats=20, random_state=0)
                    for fn, v in zip(FS[fset], pi.importances_mean):
                        imps.append(dict(overlap=OV, fold=s, feature=fn, imp=v))
        print(OV, how, s, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(f'ext_results_{OV}.csv', index=False)
    pd.DataFrame(imps).to_csv(f'ext_importance_{OV}.csv', index=False)
print('done', time.time() - t0)
