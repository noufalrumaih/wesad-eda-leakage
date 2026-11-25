# Sensitivity check: 14-layer PyTorch autoencoder with LeakyReLU hidden layers and
# a sigmoid output layer (matching the activation structure of Al-Nafjan & Aldayel, 2024).
# Evaluates under P1 (ov50, random 80:20, pre-split SMOTE) and P8 (ov0, LOSO, train-only SMOTE).
import itertools
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, GroupKFold
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, roc_auc_score, r2_score)

warnings.filterwarnings('ignore')
torch.manual_seed(0)
np.random.seed(0)

ENC = [192, 128, 96, 64, 48, 32, 16]
DEC = [32, 48, 64, 96, 128, 192]

GRID = {
    'SVM': list(itertools.product([0.1, 1, 10, 100], ['scale', 0.01, 0.1])),
    'KNN': [(k,) for k in [1, 3, 5, 7, 9, 15]],
    'LR': [(c,) for c in [0.01, 0.1, 1, 10]],
    'RF': [None],
}


class DeepAE(nn.Module):
    def __init__(self, d_in=240):
        super().__init__()
        enc_layers, prev = [], d_in
        for h in ENC:
            enc_layers += [nn.Linear(prev, h), nn.LeakyReLU(0.1)]
            prev = h
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        for h in DEC:
            dec_layers += [nn.Linear(prev, h), nn.LeakyReLU(0.1)]
            prev = h
        dec_layers += [nn.Linear(prev, d_in), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fit_ae(raw, epochs=200, batch_size=64, patience=20, seed=0):
    torch.manual_seed(seed)
    lo, hi = raw.min(), raw.max()
    Z = ((raw - lo) / (hi - lo + 1e-12)).astype(np.float32)
    X_t = torch.from_numpy(Z)
    model = DeepAE(Z.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    best_loss, wait, best_state = float('inf'), 0, None
    n = len(X_t)
    for _ in range(epochs):
        perm = torch.randperm(n)
        model.train()
        total = 0.0
        for i in range(0, n, batch_size):
            xb = X_t[perm[i:i + batch_size]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        ep_loss = total / n
        if ep_loss < best_loss - 1e-6:
            best_loss, wait = ep_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        rec = model(X_t).numpy()
    r2 = r2_score(Z.ravel(), rec.ravel())
    return model, lo, hi, r2


def encode(model, lo, hi, raw):
    Z = ((raw - lo) / (hi - lo + 1e-12)).astype(np.float32)
    model.eval()
    with torch.no_grad():
        return model.encoder(torch.from_numpy(Z)).numpy()


def smote(X, y, g, k=5, seed=0):
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(y, return_counts=True)
    maj = cnt.max()
    Xs, ys, gs = [X], [y], [g]
    for c, n in zip(cls, cnt):
        need = maj - n
        if need <= 0:
            continue
        Xc, gc = X[y == c], g[y == c]
        d = ((Xc[:, None, :] - Xc[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        nn_idx = np.argsort(d, 1)[:, :min(k, len(Xc) - 1)]
        base = rng.integers(0, len(Xc), need)
        nb = nn_idx[base, rng.integers(0, nn_idx.shape[1], need)]
        lam = rng.random((need, 1))
        Xs.append(Xc[base] + lam * (Xc[nb] - Xc[base]))
        ys.append(np.full(need, c))
        gs.append(gc[base])
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)


def make_clf(name, p):
    if name == 'SVM':
        return SVC(kernel='rbf', C=p[0], gamma=p[1], random_state=0)
    if name == 'KNN':
        return KNeighborsClassifier(n_neighbors=p[0])
    if name == 'LR':
        return LogisticRegression(C=p[0], max_iter=2000)
    return RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)


def score_of(m, X):
    if hasattr(m, 'decision_function'):
        return m.decision_function(X)
    return m.predict_proba(X)[:, 1]


def tune(name, X, y, g=None, clean=True):
    if len(GRID[name]) == 1:
        return GRID[name][0]
    if g is not None:
        splits = list(GroupKFold(5).split(X, y, g))
    else:
        splits = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    best, bp = -1.0, None
    for p in GRID[name]:
        sc = []
        for tr, va in splits:
            if clean:
                gt = g[tr] if g is not None else np.zeros(len(tr), dtype=int)
                Xt, yt, _ = smote(X[tr], y[tr], gt, seed=0)
            else:
                Xt, yt = X[tr], y[tr]
            m = make_clf(name, p).fit(Xt, yt)
            sc.append(f1_score(y[va], m.predict(X[va]), average='macro'))
        if np.mean(sc) > best:
            best, bp = np.mean(sc), p
    return bp


# P1: ov50, AE on all windows, pre-split scaling + SMOTE, 10 random 80:20 splits
df50 = pd.read_csv('windows_ov50.csv')
raw50 = np.load('raw_ov50.npy')
ae50, lo50, hi50, r2_p1 = fit_ae(raw50, seed=0)
X50 = StandardScaler().fit_transform(encode(ae50, lo50, hi50, raw50))
X50_s, y50_s, _ = smote(X50, df50.y.values, df50.subject.values, seed=0)

p1_rows = []
for seed in range(10):
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(X50_s, y50_s))
    for clf in ['SVM', 'KNN', 'RF', 'LR']:
        p = tune(clf, X50_s[tr], y50_s[tr], clean=False)
        m = make_clf(clf, p).fit(X50_s[tr], y50_s[tr])
        pred = m.predict(X50_s[te])
        p1_rows.append({
            'seed': seed, 'clf': clf,
            'acc': accuracy_score(y50_s[te], pred) * 100,
            'f1': f1_score(y50_s[te], pred, average='macro') * 100,
            'rec': recall_score(y50_s[te], pred, zero_division=0) * 100,
            'prec': precision_score(y50_s[te], pred, zero_division=0) * 100,
            'auc': roc_auc_score(y50_s[te], score_of(m, X50_s[te])),
        })
pd.DataFrame(p1_rows).to_csv('torch_ae_P1_results.csv', index=False)

# P8: ov0, LOSO, AE + scaling + SMOTE fitted inside each training fold
df0 = pd.read_csv('windows_ov0.csv')
raw0 = np.load('raw_ov0.npy')
Y0, G0 = df0.y.values, df0.subject.values

p8_rows, r2_folds = [], []
for s in np.unique(G0):
    tr, te = np.where(G0 != s)[0], np.where(G0 == s)[0]
    ae_f, lo_f, hi_f, r2_f = fit_ae(raw0[tr], seed=0)
    r2_folds.append(r2_f)
    Ztr = encode(ae_f, lo_f, hi_f, raw0[tr])
    Zte = encode(ae_f, lo_f, hi_f, raw0[te])
    sc = StandardScaler().fit(Ztr)
    Xtr0, Xte = sc.transform(Ztr), sc.transform(Zte)
    Xtr, ytr, _ = smote(Xtr0, Y0[tr], G0[tr], seed=0)
    for clf in ['SVM', 'KNN', 'RF', 'LR']:
        p = tune(clf, Xtr0, Y0[tr], G0[tr], clean=True)
        m = make_clf(clf, p).fit(Xtr, ytr)
        pred = m.predict(Xte)
        p8_rows.append({
            'subject': s, 'clf': clf,
            'acc': accuracy_score(Y0[te], pred) * 100,
            'f1': f1_score(Y0[te], pred, average='macro') * 100,
            'rec': recall_score(Y0[te], pred, zero_division=0) * 100,
            'prec': precision_score(Y0[te], pred, zero_division=0) * 100,
            'auc': roc_auc_score(Y0[te], score_of(m, Xte)),
        })
pd.DataFrame(p8_rows).to_csv('torch_ae_P8_results.csv', index=False)

print(f'Reconstruction R2: P1 (ov50) = {r2_p1:.4f}, P8 (ov0 train folds mean) = {np.mean(r2_folds):.4f}')
print('\nP1 mean:')
print(pd.DataFrame(p1_rows).groupby('clf')[['acc', 'f1', 'rec', 'prec', 'auc']].mean().round(2).to_string())
print('\nP8 mean:')
print(pd.DataFrame(p8_rows).groupby('clf')[['acc', 'f1', 'rec', 'prec', 'auc']].mean().round(2).to_string())
