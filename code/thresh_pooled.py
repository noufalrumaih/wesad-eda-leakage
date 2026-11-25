# D1/D2: pooled metrics, zero-prediction cases and per-participant (oracle) thresholds under P8.
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
w = pd.read_csv('winpred_p8.csv')
ref = pd.read_csv('results_ov0.csv'); ref = ref[(ref.split == 'LOSO') & (ref.prep == 'train')]
chk = w.groupby(['fset', 'clf', 'subject']).apply(lambda d: f1_score(d.y, d.pred, average='macro'), include_groups=False).rename('f1w').reset_index()
chk = chk.merge(ref[['fset', 'clf', 'fold', 'f1']], left_on=['fset', 'clf', 'subject'], right_on=['fset', 'clf', 'fold'])
print('max |diff| vs stored per-fold macro-F1:', float((chk.f1w - chk.f1).abs().max()))
rows = []
for (fs, c), d in w.groupby(['fset', 'clf']):
    per = d.groupby('subject')
    zero = int(sum((g.pred == 1).sum() == 0 for _, g in per))
    # oracle: best threshold per participant on the score
    def best(g):
        th = np.unique(g.score); return max(f1_score(g.y, (g.score >= t).astype(int), average='macro') for t in th)
    oracle = per.apply(best, include_groups=False).mean()
    rows.append(dict(fset=fs, clf=c, macroF1=per.apply(lambda g: f1_score(g.y, g.pred, average='macro'), include_groups=False).mean() * 100,
                     oracleF1=oracle * 100,
                     pooled_rec=recall_score(d.y, d.pred) * 100, pooled_prec=precision_score(d.y, d.pred) * 100,
                     zero_pred_participants=zero))
t = pd.DataFrame(rows).round(1); print(t.to_string(index=False)); t.to_csv('thresh_pooled.csv', index=False)
print((t.groupby('fset')[['macroF1', 'oracleF1', 'pooled_rec', 'pooled_prec']].mean()).round(1))
