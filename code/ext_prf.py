# Precision was not saved in the runs, so get it from recall, balanced accuracy and the class
# counts of each fold (exact). check_precision.py confirms this against precision_score.
import numpy as np, pandas as pd
r = pd.read_csv('ext_results_ov0.csv')
d = pd.read_csv('windows_ov0_ext.csv')
bend = d[d.cond == 'Base'].groupby('subject').t.max() + 60
is_cal = ((d.cond == 'Base') & (d.t >= d.subject.map(bend) - 300)).values
cnt = {}
for how in r.norm.unique():
    k = np.ones(len(d), bool) if how == 'P8' else ~is_cal
    g = d[k].groupby('subject').y.agg(['sum', 'count'])
    for s, row in g.iterrows(): cnt[(how, s)] = (row['sum'], row['count'] - row['sum'])
P, N = zip(*[cnt[(h, s)] for h, s in zip(r.norm, r.fold)])
r['P'], r['N'] = P, N
assert (r.P + r.N == r.n_test).all()
tp = r.rec_stress * r.P; tn = (2 * r.bacc - r.rec_stress) * r.N; fp = r.N - tn
# A participant with no window predicted as stress gets precision 0 (as in the paper, Section 3.6);
# no_stress_pred flags these folds.
r['no_stress_pred'] = (tp + fp <= 1e-9)
r['prec_stress'] = np.where(r.no_stress_pred, 0.0, tp / np.where(r.no_stress_pred, 1, tp + fp))
r['acc_check'] = (tp + tn) / r.n_test
assert np.allclose(r.acc_check, r.acc, atol=1e-6)
r.to_csv('ext_results_ov0_prf.csv', index=False)
out = r.groupby(['norm', 'fset', 'clf']).agg(acc=('acc', 'mean'), rec=('rec_stress', 'mean'),
                                              prec=('prec_stress', 'mean'), f1=('f1', 'mean'))
out = (out * 100).round(1)
out.to_csv('ext_prf_summary.csv')
print('folds with no stress prediction:', r[r.no_stress_pred][['norm', 'fset', 'clf', 'fold']].values.tolist())
for how in ['P8', 'calib']:
    print('\n==', how); print(out.loc[how].unstack('fset').to_string())
    print('mean over classifiers:\n', out.loc[how].groupby('fset').mean().round(1).to_string())
