import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

exec(open('analyze.py').read().split("g = r.groupby")[0].split("r = pd.concat")[0])
exec("def holm(p):\n" + open('analyze.py').read().split("def holm(p):\n")[1].split("g = r.groupby")[0])

n = pd.concat([pd.read_csv('norm_results_ov50.csv'), pd.read_csv('norm_results_ov0.csv')])
pd.set_option('display.width', 200)
s = n.groupby(['overlap', 'norm', 'fset', 'clf'])[['acc', 'f1', 'bacc', 'auc']].agg(['mean', 'std'])
s.columns = ['_'.join(c) for c in s.columns]
s = s.reset_index()
s.to_csv('norm_summary.csv', index=False)
for ov in ['ov0', 'ov50']:
    print(f'\n=== {ov}: macro-F1 mean (SD) by normalization ===')
    d = s[s.overlap == ov]
    t = d.pivot_table(index=['fset', 'clf'], columns='norm', values='f1_mean').round(3)
    t['calib-none'] = (t['calib'] - t['none']).round(3)
    t['session-none'] = (t['session'] - t['none']).round(3)
    print(t.to_string())
    a = d.pivot_table(index=['fset', 'clf'], columns='norm', values='acc_mean').round(3)
    print('accuracy:\n', a.to_string())

tests = []
for ov in ['ov0', 'ov50']:
    for fs in ['F1', 'F2_cleanAE', 'F3', 'F4']:
        for clf in ['SVM', 'KNN', 'RF', 'LR']:
            q = n[(n.overlap == ov) & (n.fset == fs) & (n.clf == clf)]
            x0 = q[q.norm == 'none'].set_index('fold').f1
            for how in ['calib', 'session']:
                x1 = q[q.norm == how].set_index('fold').f1
                a, b = x1.align(x0, join='inner')
                try:
                    p = wilcoxon(a, b).pvalue
                except ValueError:
                    p = 1.0
                tests.append(dict(overlap=ov, fset=fs, clf=clf, norm=how, mean_norm=a.mean(),
                                  mean_none=b.mean(), diff=a.mean() - b.mean(), p=p,
                                  rbc=rbc(a, b), n_improved=int((a > b).sum()),
                                  min_norm=a.min(), sd_norm=a.std(), sd_none=b.std()))
t = pd.DataFrame(tests)
t['p_holm'] = np.nan
for (ov, how), k in t.groupby(['overlap', 'norm']).groups.items():
    t.loc[k, 'p_holm'] = holm(t.loc[k, 'p'])
t.to_csv('norm_tests.csv', index=False)
print('\n=== Wilcoxon: normalized vs none (Holm within overlap x norm, 16 tests) ===')
print(t.round(4).to_string(index=False))
print('\nmean gain calib:', t[t.norm == 'calib'].groupby('overlap')['diff'].mean().round(3).to_dict())
print('mean gain session:', t[t.norm == 'session'].groupby('overlap')['diff'].mean().round(3).to_dict())
best = s[(s.overlap == 'ov0')].sort_values('f1_mean', ascending=False).head(8)
print('\nbest ov0:\n', best[['norm', 'fset', 'clf', 'acc_mean', 'f1_mean', 'f1_std', 'auc_mean']].round(3).to_string(index=False))
# per-subject for best calib pipeline vs none
q = n[(n.overlap == 'ov0') & (n.fset == 'F4') & (n.clf == 'LR')]
pv = q.pivot_table(index='fold', columns='norm', values='f1').round(3)
print('\nF4 LR per subject (ov0):\n', pv.sort_values('none').to_string())
print('subjects < 0.5:', (pv < 0.5).sum().to_dict(), ' min:', pv.min().round(3).to_dict(),
      ' median:', pv.median().round(3).to_dict())
