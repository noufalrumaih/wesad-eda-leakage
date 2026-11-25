# Bootstrap CIs for the three leakage main effects (macro-F1 and accuracy), plus Wilcoxon tests
# for the factors that can be paired within a split type.
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
r = pd.concat([pd.read_csv('results_ov50.csv'), pd.read_csv('results_ov0.csv')])
fsets = ['F1', 'F2_leakyAE', 'F2_cleanAE', 'F3', 'F4'] if 'F2_leakyAE' in set(r.fset) else sorted(r.fset.unique())
r = r[r.fset.isin(fsets)]
print('fsets', fsets, 'pipelines', r.groupby(['fset', 'clf']).ngroups)
seeds = sorted(r[r.split == 'random'].fold.unique()); subs = sorted(r[r.split == 'LOSO'].fold.unique())
print(len(seeds), 'seeds', len(subs), 'participants')
def cellmeans(metric, ws, wp):
    # ws: weights per seed, wp: weights per participant (bootstrap counts)
    out = {}
    for key, d in r.groupby(['split', 'prep', 'overlap', 'fset', 'clf']):
        w = ws if key[0] == 'random' else wp
        v = d.set_index('fold')[metric]
        out[key] = np.average(v.loc[list(w.keys())].values, weights=list(w.values()))
    return pd.Series(out)
def effects(c):
    c = c.copy(); c.index.names = ['split', 'prep', 'overlap', 'fset', 'clf']
    c = c.unstack(['split', 'prep', 'overlap'])
    e = {}
    e['split'] = np.mean([(c[('random', p, o)] - c[('LOSO', p, o)]).mean() for p in ['all', 'train'] for o in ['ov50', 'ov0']])
    e['smote'] = np.mean([(c[(s, 'all', o)] - c[(s, 'train', o)]).mean() for s in ['random', 'LOSO'] for o in ['ov50', 'ov0']])
    e['overlap'] = np.mean([(c[(s, p, 'ov50')] - c[(s, p, 'ov0')]).mean() for s in ['random', 'LOSO'] for p in ['all', 'train']])
    e['total'] = (c[('random', 'all', 'ov50')] - c[('LOSO', 'train', 'ov0')]).mean()
    return pd.Series(e) * 100
rng = np.random.default_rng(0)
res = {}
for metric in ['f1', 'acc']:
    point = effects(cellmeans(metric, {s: 1 for s in seeds}, {p: 1 for p in subs}))
    B = []
    for b in range(2000):
        ws = pd.Series(rng.choice(seeds, len(seeds))).value_counts().to_dict()
        wp = pd.Series(rng.choice(subs, len(subs))).value_counts().to_dict()
        B.append(effects(cellmeans(metric, ws, wp)))
    B = pd.DataFrame(B)
    res[metric] = pd.DataFrame({'effect': point, 'lo': B.quantile(0.025), 'hi': B.quantile(0.975)}).round(1)
    print(metric); print(res[metric])
pd.concat(res).to_csv('effects_ci.csv')
# paired tests within a split type: per unit (seed or participant), average over pipelines and the other factor
def rb(d):
    d = d[d != 0]; rk = pd.Series(np.abs(d)).rank().values
    return (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()
rows = []
for split in ['LOSO', 'random']:
    d = r[r.split == split]
    for fac, a, b, other in [('smote', ('prep', 'all'), ('prep', 'train'), 'overlap'), ('overlap', ('overlap', 'ov50'), ('overlap', 'ov0'), 'prep')]:
        pa = d[d[a[0]] == a[1]].groupby('fold').f1.mean(); pb = d[d[b[0]] == b[1]].groupby('fold').f1.mean()
        diff = (pa - pb.loc[pa.index]).values * 100
        rows.append(dict(split=split, factor=fac, n=len(diff), mean=diff.mean().round(1), p=wilcoxon(diff).pvalue, r=round(rb(diff), 2)))
t = pd.DataFrame(rows); print(t.round(4)); t.to_csv('effects_tests.csv', index=False)
