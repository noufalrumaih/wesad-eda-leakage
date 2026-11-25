import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

r = pd.concat([pd.read_csv('results_ov50.csv'), pd.read_csv('results_ov0.csv')])
imp = pd.concat([pd.read_csv('importance_ov50.csv'), pd.read_csv('importance_ov0.csv')])
pd.set_option('display.width', 200)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1, run)
    return adj


def rbc(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    rk = pd.Series(np.abs(d)).rank().values
    return (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()


g = r.groupby(['overlap', 'split', 'prep', 'fset', 'clf'])
summ = g[['acc', 'f1', 'bacc', 'rec_stress', 'auc']].agg(['mean', 'std'])
summ.columns = ['_'.join(c) for c in summ.columns]
summ = summ.reset_index()
summ.to_csv('summary.csv', index=False)

print('=== Replication point (ov50, random, all) ===')
print(summ[(summ.overlap == 'ov50') & (summ.split == 'random') & (summ.prep == 'all')]
      [['fset', 'clf', 'acc_mean', 'f1_mean']].round(3).to_string(index=False))

print('\n=== Clean reference (ov0, LOSO, train) ===')
print(summ[(summ.overlap == 'ov0') & (summ.split == 'LOSO') & (summ.prep == 'train')]
      [['fset', 'clf', 'acc_mean', 'acc_std', 'f1_mean', 'f1_std', 'bacc_mean', 'auc_mean']]
      .round(3).to_string(index=False))

# protocol staircase for each fset/clf
print('\n=== Macro-F1 by protocol (mean over folds) ===')
piv = summ.pivot_table(index=['fset', 'clf'], columns=['split', 'prep', 'overlap'],
                       values='f1_mean')
print(piv.round(3).to_string())
piv.to_csv('f1_by_protocol.csv')
pa = summ.pivot_table(index=['fset', 'clf'], columns=['split', 'prep', 'overlap'],
                      values='acc_mean')
pa.to_csv('acc_by_protocol.csv')

# main effect of each factor, averaged over the levels of the other two
print('\n=== Main effects on macro-F1 (leaky minus clean), averaged over the other factors ===')
m = summ.set_index(['overlap', 'split', 'prep', 'fset', 'clf'])['f1_mean']
ma = summ.set_index(['overlap', 'split', 'prep', 'fset', 'clf'])['acc_mean']
eff = []
for (fs, cl), _ in summ.groupby(['fset', 'clf']):
    def v(o, s, p, s_=m):
        return s_[(o, s, p, fs, cl)]
    for metric, s_ in [('f1', m), ('acc', ma)]:
        split_e = np.mean([v(o, 'random', p, s_) - v(o, 'LOSO', p, s_)
                           for o in ['ov50', 'ov0'] for p in ['all', 'train']])
        prep_e = np.mean([v(o, s, 'all', s_) - v(o, s, 'train', s_)
                          for o in ['ov50', 'ov0'] for s in ['random', 'LOSO']])
        ov_e = np.mean([v('ov50', s, p, s_) - v('ov0', s, p, s_)
                        for s in ['random', 'LOSO'] for p in ['all', 'train']])
        total = v('ov50', 'random', 'all', s_) - v('ov0', 'LOSO', 'train', s_)
        eff.append(dict(fset=fs, clf=cl, metric=metric, split=split_e, prep=prep_e,
                        overlap=ov_e, total=total))
eff = pd.DataFrame(eff)
eff.to_csv('effects.csv', index=False)
print(eff[eff.metric == 'f1'].round(3).to_string(index=False))
print('\nMean main effects over all fsets/clfs:')
print(eff.groupby('metric')[['split', 'prep', 'overlap', 'total']].mean().round(3))

# does overlap only matter with random splits?
print('\nSimple effects on F1 averaged over fsets/clfs:')
for s in ['random', 'LOSO']:
    for p in ['all', 'train']:
        d = summ[(summ.split == s) & (summ.prep == p)].pivot_table(
            index=['fset', 'clf'], columns='overlap', values='f1_mean')
        print(f'  overlap effect | split={s}, prep={p}: {(d.ov50 - d.ov0).mean():.3f}')
for o in ['ov50', 'ov0']:
    for s in ['random', 'LOSO']:
        d = summ[(summ.overlap == o) & (summ.split == s)].pivot_table(
            index=['fset', 'clf'], columns='prep', values='f1_mean')
        print(f'  prep effect | overlap={o}, split={s}: {(d["all"] - d["train"]).mean():.3f}')

# AE fit scope
print('\n=== AE fit scope (leaky AE minus clean AE), F1 by protocol ===')
a = summ[summ.fset.isin(['F2_leakyAE', 'F2_cleanAE'])].pivot_table(
    index=['overlap', 'split', 'prep', 'clf'], columns='fset', values='f1_mean')
print((a.F2_leakyAE - a.F2_cleanAE).groupby(level=[0, 1, 2]).mean().round(3))

# RQ2/RQ3 under P8, Wilcoxon across subjects
c = r[(r.overlap == 'ov0') & (r.split == 'LOSO') & (r.prep == 'train')]
tests = []
for clf in ['SVM', 'KNN', 'RF', 'LR']:
    for a_, b_, rq in [('F2_cleanAE', 'F1', 'RQ2'), ('F4', 'F3', 'RQ3'), ('F3', 'F1', 'ext')]:
        x = c[(c.clf == clf) & (c.fset == a_)].set_index('fold').f1
        y = c[(c.clf == clf) & (c.fset == b_)].set_index('fold').f1
        x, y = x.align(y, join='inner')
        try:
            p = wilcoxon(x, y).pvalue
        except ValueError:
            p = 1.0
        tests.append(dict(rq=rq, clf=clf, a=a_, b=b_, mean_a=x.mean(), mean_b=y.mean(),
                          diff=x.mean() - y.mean(), p=p, rbc=rbc(x, y)))
t = pd.DataFrame(tests)
t['p_holm'] = np.nan
for rq in t.rq.unique():
    k = t.rq == rq
    t.loc[k, 'p_holm'] = holm(t.loc[k, 'p'])
t.to_csv('tests.csv', index=False)
print('\n=== Clean-protocol comparisons (Wilcoxon across 15 subjects, Holm within RQ) ===')
print(t.round(4).to_string(index=False))

# Leaky vs clean protocol per subject (KNN F1 replication pipeline)
print('\n=== Per-subject clean LOSO macro-F1, KNN F1 and RF F4 ===')
for fs, cl in [('F1', 'KNN'), ('F4', 'RF')]:
    s = c[(c.fset == fs) & (c.clf == cl)][['fold', 'f1', 'acc']].sort_values('f1')
    print(fs, cl, s.round(3).to_string(index=False))

# importance
print('\n=== Permutation importance (RF, F4) ===')
iv = imp.groupby(['overlap', 'split', 'prep', 'feature']).imp.mean().reset_index()
for (o, s, p), d in iv.groupby(['overlap', 'split', 'prep']):
    print(o, s, p, d.sort_values('imp', ascending=False).head(8)
          [['feature', 'imp']].round(4).to_string(index=False))
iv.to_csv('importance_summary.csv', index=False)
