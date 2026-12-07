"""Replay for Eren & Navruz (2022): stress vs. baseline, wrist EDA + heart rate (F4),
60 s windows shifted by 1 s, five-hidden-layer ReLU network; random 80:20 split vs. LOSO.
KNN (k = 5) is included for reference. Output: replay_results_eren.csv
"""
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
import prep, replay as R
from replay_clf import fit_eval as _fe, add, out
import replay_clf as C
from replay import F4

def make(name, seed=0):
    if name == 'NN':
        return MLPClassifier((64, 64, 32, 32, 16), activation='relu', max_iter=200,
                             early_stopping=True, random_state=seed)
    return R.clf(name, seed)
C.make = make
C.OUT = 'replay_results_eren.csv'

df, _ = prep.build(1)
df = df[df.cond.isin(['Base', 'TSST'])].reset_index(drop=True)
df[F4] = df[F4].fillna(df[F4].median())
X, y, g = df[F4].values, df.y.values, df.subject.values
print('windows', len(y), 'stress', int(y.sum()), flush=True)
for c in ['NN', 'KNN']:
    add('Eren', '60 s windows, 1 s shift, random 80:20', 'F4', c, C.rand(X, y, c, seeds=range(3)))
    add('Eren', '60 s windows, 1 s shift, LOSO', 'F4', c, C.loso(X, y, g, c))
