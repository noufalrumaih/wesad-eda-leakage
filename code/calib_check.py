# C3: does the settled-calibration gain come from rest windows next to the calibration period?
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score
from scipy.stats import wilcoxon
w = pd.read_csv('winpred_late.csv')
df = pd.read_csv('windows_ov0.csv')
w = w.merge(df[['cond', 't']], left_on='idx', right_index=True)
# check: reproduce stored late results (all windows)
ref = pd.read_csv('norm_results_ov0_late.csv')
a = w.groupby(['norm', 'fset', 'clf', 'subject']).apply(lambda d: f1_score(d.y, d.pred, average='macro'), include_groups=False).rename('f').reset_index()
ref = ref.rename(columns={'fold': 'subject'})
m = a.merge(ref[['norm', 'fset', 'clf', 'subject', 'f1']], on=['norm', 'fset', 'clf', 'subject'])
print('reproduction max |diff|:', float((m.f - m.f1).abs().max()), len(m))
bend = df[df.cond == 'Base'].groupby('subject').t.max() + 60
calstart = bend - 300
w['gap_drop'] = (w.cond == 'Base') & (w.t + 60 > w.subject.map(calstart) - 300)   # windows ending within 5 min before calibration
SUB = {'(a) all evaluation windows': w.cond.notna(),
       '(b) stress vs amusement only': w.cond.isin(['TSST', 'Fun']),
       '(c) 5-min gap before calibration': ~w.gap_drop}
def rb(d):
    d = d[d != 0]; rk = pd.Series(np.abs(d)).rank().values
    return (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum() if len(d) else 0
rows = []
for name, mask in SUB.items():
    d = w[mask]
    per = d.groupby(['norm', 'fset', 'clf', 'subject']).apply(lambda g: pd.Series(dict(
        f1=f1_score(g.y, g.pred, average='macro'), rec=recall_score(g.y, g.pred, zero_division=0),
        prec=precision_score(g.y, g.pred, zero_division=0))), include_groups=False).reset_index()
    piv = per.pivot_table(index=['fset', 'clf', 'subject'], columns='norm', values=['f1', 'rec', 'prec'])
    for (fs, c), g in piv.groupby(level=[0, 1]):
        diff = (g[('f1', 'calib')] - g[('f1', 'none')]).values * 100
        rows.append(dict(subset=name, fset=fs, clf=c, none=g[('f1', 'none')].mean() * 100, calib=g[('f1', 'calib')].mean() * 100,
                         gain=diff.mean(), p=wilcoxon(diff).pvalue if np.any(diff) else 1, r=rb(diff),
                         rec_none=g[('rec', 'none')].mean() * 100, rec_cal=g[('rec', 'calib')].mean() * 100,
                         prec_none=g[('prec', 'none')].mean() * 100, prec_cal=g[('prec', 'calib')].mean() * 100))
    print(name, 'windows per participant:', round(len(d) / w.subject.nunique() / 32, 1))
R = pd.DataFrame(rows)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj
R['p_holm'] = R.groupby('subset').p.transform(holm)
R.round(3).to_csv('calib_check.csv', index=False)
print(R.groupby('subset')[['none', 'calib', 'gain']].mean().round(1))
print(R.groupby(['subset', 'fset'])[['none', 'calib', 'gain', 'rec_none', 'rec_cal', 'prec_none', 'prec_cal']].mean().round(1).to_string())
print(R[R.p_holm < 0.05][['subset', 'fset', 'clf', 'gain', 'p_holm']].round(3).to_string())
