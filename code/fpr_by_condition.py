# False-positive breakdown across the two non-stress conditions (Base vs Fun)
# under P8 and after settled rest calibration. Reads winpred_p8.csv, winpred_late.csv
# and windows_ov0.csv from the current folder.
import pandas as pd

df0 = pd.read_csv('windows_ov0.csv')
wp8 = pd.read_csv('winpred_p8.csv').merge(df0[['cond', 't']], left_on='idx', right_index=True)
wlate = pd.read_csv('winpred_late.csv').merge(df0[['cond', 't']], left_on='idx', right_index=True)

rows = []
for (fset, clf), g in wp8.groupby(['fset', 'clf']):
    for cond in ['Base', 'Fun']:
        sub = g[g.cond == cond]
        rows.append({
            'fset': fset, 'clf': clf, 'cond': cond,
            'fpr_pct': (sub.pred == 1).mean() * 100,
            'n_fp': int((sub.pred == 1).sum()),
            'n_win': len(sub),
        })
fp_p8 = pd.DataFrame(rows)
fp_p8.to_csv('fpr_base_vs_fun_p8.csv', index=False)

late_rows = []
for (norm, fset, clf), g in wlate.groupby(['norm', 'fset', 'clf']):
    for cond in ['Base', 'Fun']:
        sub = g[g.cond == cond]
        late_rows.append({
            'norm': norm, 'fset': fset, 'clf': clf, 'cond': cond,
            'fpr_pct': (sub.pred == 1).mean() * 100,
        })
fp_cal = pd.DataFrame(late_rows)
fp_cal.to_csv('fpr_base_vs_fun_calib.csv', index=False)

print('P8 mean FPR (%) by condition:')
print(fp_p8.groupby(['fset', 'cond'])['fpr_pct'].mean().unstack().round(2).to_string())
print('\nSettled rest calibration FPR (%) by condition:')
print(fp_cal.groupby(['fset', 'cond', 'norm'])['fpr_pct'].mean().unstack().round(2).to_string())
