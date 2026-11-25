import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import sys
OV = sys.argv[1] if len(sys.argv) > 1 else 'ov0'
r = pd.read_csv(f'ext_results_{OV}.csv')
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj
def rb(d):
    d = d[d != 0]; rk = pd.Series(np.abs(d)).rank().values
    return (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum() if len(d) else 0
for how in r.norm.unique():
    s = r[r.norm == how]
    print(f'\n=== {how}: macro-F1 % mean (SD) ; stress recall % ; AUC')
    t = s.groupby(['fset', 'clf']).agg(f1=('f1', 'mean'), sd=('f1', 'std'), rec=('rec_stress', 'mean'), auc=('auc', 'mean'))
    t = (t * 100).round(1); t['auc'] = (t['auc'] / 100).round(3)
    print(t.unstack('fset').to_string())
    print('mean over classifiers:', (s.groupby('fset').f1.mean() * 100).round(1).to_dict(),
          'worst participant (mean clf):', (s.groupby(['fset', 'fold']).f1.mean().groupby('fset').min() * 100).round(1).to_dict())
# tests vs F4 under P8
s = r[r.norm == 'P8']; T = []
for fs in ['F4+T', 'F4+B', 'F4+T+B']:
    for c in s.clf.unique():
        a = s[(s.fset == fs) & (s.clf == c)].set_index('fold').f1
        b = s[(s.fset == 'F4') & (s.clf == c)].set_index('fold').f1
        d = (a - b.loc[a.index]).values
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1
        T.append(dict(cmp=f'{fs} vs F4', clf=c, diff=d.mean() * 100, p=p, r=rb(d)))
T = pd.DataFrame(T); T['p_holm'] = holm(T.p); print('\n', T.round(3).to_string())
# HGB / MLP vs the old classifiers
T2 = []
for fs in ['F4', 'F4+T+B']:
    for c in ['HGB', 'MLP']:
        for o in ['SVM', 'KNN', 'RF', 'LR']:
            a = s[(s.fset == fs) & (s.clf == c)].set_index('fold').f1; b = s[(s.fset == fs) & (s.clf == o)].set_index('fold').f1
            d = (a - b.loc[a.index]).values
            T2.append(dict(fset=fs, cmp=f'{c} vs {o}', diff=d.mean() * 100, p=wilcoxon(d).pvalue))
T2 = pd.DataFrame(T2); T2['p_holm'] = holm(T2.p); print('\n', T2.round(3).to_string())
# calibration effect
if 'calib' in r.norm.unique():
    T3 = []
    for fs in r.fset.unique():
        for c in r.clf.unique():
            a = r[(r.norm == 'calib') & (r.fset == fs) & (r.clf == c)].set_index('fold').f1
            b = r[(r.norm == 'none') & (r.fset == fs) & (r.clf == c)].set_index('fold').f1
            d = (a - b.loc[a.index]).values
            T3.append(dict(fset=fs, clf=c, diff=d.mean() * 100, p=wilcoxon(d).pvalue if np.any(d) else 1))
    T3 = pd.DataFrame(T3); T3['p_holm'] = holm(T3.p); print('\n', T3.round(3).to_string())
    print(T3.groupby('fset')['diff'].mean().round(1))
    T.to_csv(f'ext_tests_{OV}.csv', index=False); T2.to_csv(f'ext_clf_tests_{OV}.csv', index=False); T3.to_csv(f'ext_calib_tests_{OV}.csv', index=False)
imp = pd.read_csv(f'ext_importance_{OV}.csv')
print('\n', imp.groupby('feature').imp.agg(['mean', 'std']).sort_values('mean', ascending=False).round(4).to_string())
