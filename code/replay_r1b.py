"""R1b: Indikawati-style records - single 0.25-s samples of wrist EDA, TEMP and BVP
(BVP averaged to 4 Hz), random 80:20 split vs. LOSO, plus within-person 60:40 split."""
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
from prep import SUBS, quest, load, OFF, COND
from replay import rand, loso, fit_eval
from sklearn.model_selection import train_test_split
rows = []
for s in SUBS:
    eda, tmp, bvp = load(s, 'EDA'), load(s, 'TEMP'), load(s, 'BVP')
    n = min(len(eda), len(tmp), len(bvp) // 16)
    bv = bvp[:n * 16].reshape(n, 16).mean(1)
    for cond, a, b in quest(s):
        if cond not in COND: continue
        i0, i1 = int(round((OFF[s]['xcorr'] + a) * 4)), int(round((OFF[s]['xcorr'] + b) * 4))
        for i in range(i0, min(i1, n)):
            rows.append((s, COND[cond], eda[i], tmp[i], bv[i]))
d = pd.DataFrame(rows, columns=['s', 'y', 'eda', 'temp', 'bvp'])
X, y, g = d[['eda', 'temp', 'bvp']].values, d.y.values, d.s.values
out = []
r = rand(X, y, 'KNN'); out.append(('samples EDA+TEMP+BVP, random 80:20', r))
r = loso(X, y, g, 'KNN'); out.append(('samples EDA+TEMP+BVP, LOSO', r))
a, f = [], []
for s in np.unique(g):
    m = g == s
    for sd in range(3):
        tr, te = train_test_split(np.where(m)[0], test_size=0.4, stratify=y[m], random_state=sd)
        q = fit_eval('KNN', X[tr], y[tr], X[te], y[te]); a.append(q[0]); f.append(q[1])
out.append(('samples EDA+TEMP+BVP, within-person random 60:40', (np.mean(a), np.mean(f))))
res = pd.DataFrame([dict(replay='R1b', design=k, features='EDA+TEMP+BVP samples', clf='KNN', acc=round(100*v[0], 1), macro_f1=round(100*v[1], 1)) for k, v in out])
print(res.to_string()); res.to_csv('replay_results_R1b.csv', index=False)
