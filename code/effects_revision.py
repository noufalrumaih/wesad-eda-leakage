# Leakage effects (macro-F1 points) computed in several ways, with bootstrap CIs.
#   A  LOSO = mean of per-participant macro-F1, as in the paper (13.0 / 4.2 / 1.6 / 18.5)
#   B  LOSO macro-F1 pooled over all held-out windows
#   C  as B, pre-split protocols scored on real windows only (results_ov*_realtest.csv)
#   C2 as A, pre-split protocols scored on real windows only
#   D  as C, scaling and SMOTE separated (results_ov*_prepsplit.csv)
# Each over the 20 pipelines and with every feature set weighted equally. Bootstrap: 2,000
# resamples of participants (LOSO) and seeds (random), same resample for all pipelines as in
# boot_effects.py. Output: effects_revision.csv
import os
import numpy as np
import pandas as pd

B = 2000
rng = np.random.default_rng(12345)
SUBS = ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11', 'S13', 'S14', 'S15', 'S16', 'S17']
SEEDS = [str(i) for i in range(10)]
FSETS = ['F1', 'F2_cleanAE', 'F2_leakyAE', 'F3', 'F4']
CLFS = ['SVM', 'KNN', 'RF', 'LR']
PIPES = [(f, c) for f in FSETS for c in CLFS]
OVS = ['ov0', 'ov50']

neg = {}
for ov in OVS:
    w = pd.read_csv(f'windows_{ov}.csv')
    for s, grp in w.groupby('subject'):
        neg[(ov, s)] = int((grp.y == 0).sum())


def with_counts(r, ov):
    # tp/fp/fn/tn for the LOSO rows of results_<ov>.csv, from acc, recall and n_test. This is
    # exact: the number of non-stress windows per participant is known and SMOTE only adds stress.
    r = r.copy()
    lo = r.split == 'LOSO'
    n_neg = np.array([neg.get((ov, f), 0) for f in r.fold])
    n_pos = r.n_test.values - n_neg
    tp = np.rint(r.rec_stress.values * n_pos)
    tn = np.rint(r.acc.values * r.n_test.values) - tp
    r['tp'], r['fn'], r['tn'], r['fp'] = tp, n_pos - tp, tn, n_neg - tn
    assert not ((r.loc[lo, ['tp', 'fp', 'fn', 'tn']] < 0).any().any()), 'count reconstruction failed'
    return r


# arrays per cell: LOSO -> (15 x 4 counts [tp, fp, fn, tn], 15 f1); random -> (None, 10 f1)
cells = {}


def put(tag, df):
    for (ov, split, prep, fset, clf), g in df.groupby(['overlap', 'split', 'prep', 'fset', 'clf']):
        g = g.set_index('fold')
        if split == 'LOSO':
            cells[(tag, ov, split, prep, fset, clf)] = (g.loc[SUBS, ['tp', 'fp', 'fn', 'tn']].values.astype(float),
                                                         g.loc[SUBS, 'f1'].values)
        else:
            cells[(tag, ov, split, prep, fset, clf)] = (None, g.loc[SEEDS, 'f1'].values)


for ov in OVS:
    put('orig', with_counts(pd.read_csv(f'results_{ov}.csv', dtype={'fold': str}), ov))
    if os.path.exists(f'results_{ov}_realtest.csv'):
        put('real', pd.read_csv(f'results_{ov}_realtest.csv', dtype={'fold': str}).query("test == 'real'"))
    if os.path.exists(f'results_{ov}_prepsplit.csv'):
        put('fb', pd.read_csv(f'results_{ov}_prepsplit.csv', dtype={'fold': str}).query("test == 'real'"))
HAVE_REAL = any(k[0] == 'real' for k in cells)
HAVE_FB = HAVE_REAL and any(k[0] == 'fb' for k in cells)


def cell(tag, ov, split, prep, fset, clf):
    if prep == 'all' and tag in ('real', 'fb'):
        return cells[('real', ov, split, prep, fset, clf)]
    if prep in ('scaleall', 'smoteall'):
        return cells[('fb', ov, split, prep, fset, clf)]
    return cells[('orig', ov, split, prep, fset, clf)]


def mf1(c):
    tp, fp, fn, tn = c
    fs = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fn_ = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    return (fs + fn_) / 2


def score(cl, split, pooled, si, ki):
    counts, f1 = cl
    if split == 'LOSO':
        return mf1(counts[si].sum(0)) if pooled else f1[si].mean()
    return f1[ki].mean()


def per_pipeline(tag, pooled, si, ki):
    # effect of each factor for each of the 20 pipelines (fractions)
    preps = ['all', 'train'] + (['scaleall', 'smoteall'] if tag == 'fb' else [])
    rows = []
    for fset, clf in PIPES:
        sc = {(ov, s, p): score(cell(tag, ov, s, p, fset, clf), s, pooled, si, ki)
              for ov in OVS for s in ['random', 'LOSO'] for p in preps}
        e = dict(fset=fset.split('_')[0])
        e['split'] = np.mean([sc[(ov, 'random', p)] - sc[(ov, 'LOSO', p)] for ov in OVS for p in ['all', 'train']])
        e['prep'] = np.mean([sc[(ov, s, 'all')] - sc[(ov, s, 'train')] for ov in OVS for s in ['random', 'LOSO']])
        e['overlap'] = np.mean([sc[('ov50', s, p)] - sc[('ov0', s, p)] for s in ['random', 'LOSO'] for p in ['all', 'train']])
        e['total'] = sc[('ov50', 'random', 'all')] - sc[('ov0', 'LOSO', 'train')]
        if tag == 'fb':
            e['scaling'] = np.mean([((sc[(ov, s, 'all')] - sc[(ov, s, 'smoteall')]) +
                                     (sc[(ov, s, 'scaleall')] - sc[(ov, s, 'train')])) / 2
                                    for ov in OVS for s in ['random', 'LOSO']])
            e['smote'] = np.mean([((sc[(ov, s, 'all')] - sc[(ov, s, 'scaleall')]) +
                                   (sc[(ov, s, 'smoteall')] - sc[(ov, s, 'train')])) / 2
                                  for ov in OVS for s in ['random', 'LOSO']])
        rows.append(e)
    return pd.DataFrame(rows)


def summarize(d):
    ks = [k for k in d.columns if k != 'fset']
    all20 = {k: 100 * d[k].mean() for k in ks}
    equal = {k: 100 * d.groupby('fset')[k].mean().mean() for k in ks}   # F2 variants averaged
    return {'20 pipelines': all20, 'equal per feature set': equal}


variants = [('A: per-participant mean (as in paper)', 'orig', False),
            ('B: pooled LOSO', 'orig', True)]
if HAVE_REAL:
    variants += [('C: pooled LOSO, pre-split protocols on real windows', 'real', True),
                 ('C2: per-participant mean, pre-split protocols on real windows', 'real', False)]
if HAVE_FB:
    variants += [('D: pooled LOSO, real windows, scaling and SMOTE separated', 'fb', True)]

si0, ki0 = np.arange(15), np.arange(10)
out = []
for name, tag, pooled in variants:
    pt = summarize(per_pipeline(tag, pooled, si0, ki0))
    draws = {w: {k: [] for k in pt[w]} for w in pt}
    for _ in range(B):
        si, ki = rng.integers(0, 15, 15), rng.integers(0, 10, 10)
        sm = summarize(per_pipeline(tag, pooled, si, ki))
        for w in sm:
            for k in sm[w]:
                draws[w][k].append(sm[w][k])
    for w in pt:
        for k in pt[w]:
            lo, hi = np.percentile(draws[w][k], [2.5, 97.5])
            out.append(dict(variant=name, weighting=w, effect=k,
                            estimate=round(pt[w][k], 1), ci_lo=round(lo, 1), ci_hi=round(hi, 1)))
            print(out[-1], flush=True)
pd.DataFrame(out).to_csv('effects_revision.csv', index=False)
print('written effects_revision.csv')
