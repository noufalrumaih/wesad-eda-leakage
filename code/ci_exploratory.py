# Participant-bootstrap 95% CIs for the exploratory effects (calibration, temperature, heart
# rate, feature sets). Effect = mean paired difference in per-participant macro-F1, averaged over
# classifiers; 2,000 resamples, the same resample for every classifier. Output: ci_exploratory.csv
import numpy as np
import pandas as pd

B = 2000
rng = np.random.default_rng(2026)
C4 = ['SVM', 'KNN', 'RF', 'LR']
C6 = C4 + ['HGB', 'MLP']


def diffs(df, a, b, clfs):
    # a, b: column filters, e.g. {'fset': 'F4', 'norm': 'calib'}; returns participants x classifiers
    sel = lambda f: df[np.logical_and.reduce([df[k] == v for k, v in f.items()])]
    A = sel(a).pivot_table(index='fold', columns='clf', values='f1')[clfs]
    Bm = sel(b).pivot_table(index='fold', columns='clf', values='f1')[clfs]
    return (A - Bm).dropna().values


def ci(d):
    pt = d.mean()
    n = d.shape[0]
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return round(100 * pt, 1), round(100 * lo, 1), round(100 * hi, 1)


late = pd.read_csv('norm_results_ov0_late.csv')
ext = pd.read_csv('ext_results_ov0.csv')
p8 = pd.read_csv('results_ov0.csv')
p8 = p8[(p8.split == 'LOSO') & (p8.prep == 'train')]

rows = []


def add(label, d):
    e, lo, hi = ci(d)
    rows.append(dict(effect=label, estimate=e, ci_lo=lo, ci_hi=hi, n_participants=d.shape[0]))
    print(rows[-1])


blocks = []
for f in ['F1', 'F2_cleanAE', 'F3', 'F4']:
    d = diffs(late, {'fset': f, 'norm': 'calib'}, {'fset': f, 'norm': 'none'}, C4)
    blocks.append(d)
    add(f'settled calibration vs none, {f} (4 classifiers)', d)
add('settled calibration vs none, all 16 pipelines', np.hstack(blocks))
add('session z-score vs none, F4', diffs(late, {'fset': 'F4', 'norm': 'session'}, {'fset': 'F4', 'norm': 'none'}, C4))
add('temperature F4+T vs F4, P8 (6 classifiers)', diffs(ext, {'fset': 'F4+T', 'norm': 'P8'}, {'fset': 'F4', 'norm': 'P8'}, C6))
add('temperature F4+T vs F4, P8 (4 classifiers)', diffs(ext, {'fset': 'F4+T', 'norm': 'P8'}, {'fset': 'F4', 'norm': 'P8'}, C4))
add('calibration, F4, further analysis (6 classifiers)', diffs(ext, {'fset': 'F4', 'norm': 'calib'}, {'fset': 'F4', 'norm': 'none'}, C6))
add('calibration, F4+T, further analysis (6 classifiers)', diffs(ext, {'fset': 'F4+T', 'norm': 'calib'}, {'fset': 'F4+T', 'norm': 'none'}, C6))
add('heart rate F4 vs F3, P8 (4 classifiers)', diffs(p8, {'fset': 'F4'}, {'fset': 'F3'}, C4))
add('extended EDA F3 vs F1, P8', diffs(p8, {'fset': 'F3'}, {'fset': 'F1'}, C4))
add('autoencoder F2 (clean) vs F1, P8', diffs(p8, {'fset': 'F2_cleanAE'}, {'fset': 'F1'}, C4))
pd.DataFrame(rows).to_csv('ci_exploratory.csv', index=False)
