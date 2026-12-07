# Pre-split scaling and pre-split SMOTE separately. run.py changes both together
# (prep='all': both on all windows; prep='train': both on the training part). Two mixed cells:
#   prep='scaleall' - scaler on all windows, SMOTE on the training part
#   prep='smoteall' - SMOTE on all windows before the split, scaler on the training part
# For 'smoteall' the synthetic windows are made as in run.py (in the space standardized over all
# windows) and transformed back, so the data are the same as for prep='all' and only the scaler
# differs. Scored on all and on real test windows, as in realtest.py.
# python prep_split.py ov50 / python prep_split.py ov0   [--fsets F1,F3,F4]
# Output: results_<ov>_prepsplit.csv
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.exceptions import ConvergenceWarning
import run_common as L

warnings.filterwarnings('ignore', category=ConvergenceWarning)
OV = sys.argv[1]
FSETS = L.FSETS
if '--fsets' in sys.argv:
    FSETS = sys.argv[sys.argv.index('--fsets') + 1].split(',')

df, raw, Y, G = L.load_data(OV)
feats = L.Features(df, raw)
rows = []
t0 = time.time()


def evaluate(m, Xte, yte, base):
    r = dict(base, n_test=len(yte))
    r.update(L.metrics(yte, m.predict(Xte), L.score_of(m, Xte)))
    return r


for split in ['random', 'LOSO']:
    for fold, tr, te in L.outer_splits(split, Y, G):
        for fset in FSETS:
            X = feats.get(fset, split, fold, tr)

            # scaleall
            sc = StandardScaler().fit(X)
            Xs = sc.transform(X)
            Xtr0, ytr0, gtr0 = Xs[tr], Y[tr], G[tr]
            Xtr, ytr, _ = L.smote(Xtr0, ytr0, gtr0, seed=0)
            for clf in L.CLFS:
                p = L.tune(clf, Xtr0, ytr0, gtr0, split == 'LOSO', True)
                m = L.make(clf, p).fit(Xtr, ytr)
                base = dict(overlap=OV, split=split, prep='scaleall', fold=str(fold), fset=fset,
                            clf=clf, param=str(p), test='real', n_synthetic=0)
                rows.append(evaluate(m, Xs[te], Y[te], base))

            # smoteall
            Xa_std, ya, ga = L.smote(Xs, Y, G, seed=0)
            Xa = sc.inverse_transform(Xa_std)          # back to feature units
            is_syn = np.arange(len(ya)) >= len(Y)
            if split == 'LOSO':
                te_m = ga == fold
            else:
                sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=fold)
                _, tea = next(sss.split(np.zeros(len(ya)), ya))
                te_m = np.zeros(len(ya), bool)
                te_m[tea] = True
            sc2 = StandardScaler().fit(Xa[~te_m])
            Xtr, ytr, gtr = sc2.transform(Xa[~te_m]), ya[~te_m], ga[~te_m]
            for clf in L.CLFS:
                p = L.tune(clf, Xtr, ytr, gtr, split == 'LOSO', False)
                m = L.make(clf, p).fit(Xtr, ytr)
                for test, mask in [('all', te_m), ('real', te_m & ~is_syn)]:
                    base = dict(overlap=OV, split=split, prep='smoteall', fold=str(fold), fset=fset,
                                clf=clf, param=str(p), test=test, n_synthetic=int((mask & is_syn).sum()))
                    rows.append(evaluate(m, sc2.transform(Xa[mask]), ya[mask], base))
        print(OV, split, fold, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(f'results_{OV}_prepsplit.csv', index=False)
print('done', f'{time.time() - t0:.0f}s')
