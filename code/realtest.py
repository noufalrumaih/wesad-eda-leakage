# P1, P2, P5, P6 (scaler + SMOTE on all windows before splitting) scored on real windows only.
# With SMOTE before the split, the test sets also contain synthetic windows (random split: drawn
# from the augmented set; LOSO: a synthetic window belongs to the participant of its base sample).
# Training is the same as in run.py; each model is scored on
#   test='all'  - all test windows, as in run.py (should reproduce results_<ov>.csv)
#   test='real' - real test windows only
# python realtest.py ov50 / python realtest.py ov0   (--fsets F1,F3,F4 skips the AE, much faster)
# Output: results_<ov>_realtest.csv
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
for split in ['random', 'LOSO']:
    prep = 'all'
    for fold, tr, te in L.outer_splits(split, Y, G):
        for fset in FSETS:
            X = feats.get(fset, split, fold, tr)
            sc = StandardScaler().fit(X)
            Xa, ya, ga = L.smote(sc.transform(X), Y, G, seed=0)
            is_syn = np.arange(len(ya)) >= len(Y)
            if split == 'LOSO':
                te_m = ga == fold
            else:
                sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=fold)
                _, tea = next(sss.split(np.zeros(len(ya)), ya))
                te_m = np.zeros(len(ya), bool)
                te_m[tea] = True
            Xtr, ytr, gtr = Xa[~te_m], ya[~te_m], ga[~te_m]
            for clf in L.CLFS:
                p = L.tune(clf, Xtr, ytr, gtr, split == 'LOSO', False)
                m = L.make(clf, p).fit(Xtr, ytr)
                for test, mask in [('all', te_m), ('real', te_m & ~is_syn)]:
                    Xte, yte = Xa[mask], ya[mask]
                    yp = m.predict(Xte)
                    r = dict(overlap=OV, split=split, prep=prep, fold=str(fold), fset=fset, clf=clf,
                             param=str(p), test=test, n_test=len(yte), n_synthetic=int((mask & is_syn).sum()))
                    r.update(L.metrics(yte, yp, L.score_of(m, Xte)))
                    rows.append(r)
        print(OV, split, fold, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(f'results_{OV}_realtest.csv', index=False)

# the 'all' rows should be the same as run.py (if the library versions are the same)
res = pd.DataFrame(rows)
try:
    old = pd.read_csv(f'results_{OV}.csv', dtype={'fold': str})
    old = old[old.prep == 'all']
    chk = res[res.test == 'all'].merge(old, on=['split', 'fold', 'fset', 'clf'], suffixes=('', '_old'))
    d = (chk.f1 - chk.f1_old).abs().max()
    print(f'check against results_{OV}.csv: {len(chk)} rows matched, max |f1 difference| = {d:.2e}')
    if d > 1e-9:
        print('WARNING: the re-run does not reproduce run.py exactly (library versions?). '
              'Compare test=real with test=all from this file, not with results_<ov>.csv.')
except FileNotFoundError:
    print(f'results_{OV}.csv not found: reproduction check skipped')
print('done', f'{time.time() - t0:.0f}s')
