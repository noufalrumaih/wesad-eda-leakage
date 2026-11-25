import numpy as np, pandas as pd
from scipy.stats import wilcoxon
exec("def holm(p):\n" + open('analyze.py').read().split("def holm(p):\n")[1].split("g = r.groupby")[0])
n = pd.concat([pd.read_csv('norm_results_ov50_late.csv'), pd.read_csv('norm_results_ov0_late.csv')])
s = n.groupby(['overlap','norm','fset','clf'])[['acc','f1','bacc','auc']].agg(['mean','std'])
s.columns=['_'.join(c) for c in s.columns]; s=s.reset_index(); s.to_csv('late_summary.csv',index=False)
rows=[]
for ov in ['ov0','ov50']:
  for fs in ['F1','F2_cleanAE','F3','F4']:
    for clf in ['SVM','KNN','RF','LR']:
      q=n[(n.overlap==ov)&(n.fset==fs)&(n.clf==clf)]
      for how in ['calib','session']:
       a=q[q.norm==how].set_index('fold').f1; b=q[q.norm=='none'].set_index('fold').f1; a,b=a.align(b,join='inner')
       p=wilcoxon(a,b).pvalue if (a!=b).any() else 1.0
       aa=q[q.norm==how].acc.mean(); ab=q[q.norm=='none'].acc.mean()
       au=q[q.norm==how].auc.mean()
       rows.append(dict(overlap=ov,norm=how,fset=fs,clf=clf,none=b.mean(),normed=a.mean(),diff=a.mean()-b.mean(),acc_none=ab,acc_normed=aa,auc_normed=au,sd_normed=a.std(),min_normed=a.min(),min_none=b.min(),med_normed=a.median(),med_none=b.median(),below50_none=int((b<0.5).sum()),n_improved=int((a>b).sum()),n_below50=int((a<0.5).sum()),p=p,rbc=rbc(a,b)))
t=pd.DataFrame(rows); t['p_holm']=np.nan
for ov,k in t.groupby(['overlap','norm']).groups.items(): t.loc[k,'p_holm']=holm(t.loc[k,'p'])
t.to_csv('late_tests.csv',index=False)
pd.set_option('display.width',250)
print(t.round(3).to_string(index=False))
print('mean gain:',t.groupby(['overlap','norm'])['diff'].mean().round(3).to_dict())
print(t.groupby(['overlap','norm','fset'])[['none','normed','diff']].mean().round(3).to_string())
q=n[(n.overlap=='ov0')&(n.fset=='F4')&(n.clf=='LR')]
print(q.pivot_table(index='fold',columns='norm',values='f1').round(3).sort_values('none').to_string())
