# Compare our labels with the synchronized files distributed with WESAD (SX.pkl). Used only for this check.
# 1. Wrist offset of the official files: position of the pkl wrist EDA inside the raw E4 EDA.csv (exact match).
# 2. Start of the official files in the chest clock: position of the pkl chest ECG inside SX_respiban.txt
#    (the pkl ECG is a linear transform of the raw channel, so the match is exact).
# 3. Condition boundaries: SX_quest.csv (chest clock) vs the official label vector (700 Hz).
# 4. Each window of windows_ov0.csv / windows_ov50.csv is mapped onto the official labels: fraction of its
#    60 s that carries the official label of its condition.
# Run from the working folder (offsets.json, SX_chest.json, windows_*.csv). Writes label_check_subjects.csv
# and label_check_windows.csv.
import os, json, pickle
import numpy as np, pandas as pd
D = os.environ.get('WESAD_DIR', 'WESAD')
OFF = json.load(open('offsets.json'))
LAB = {'Base': 1, 'TSST': 2, 'Fun': 3}
def mmss(v):
    v = float(v); m = int(v); return m * 60 + round((v - m) * 100)
def quest(s):
    rows = [l.strip().split(';') for l in open(f'{D}/{s}/{s}_quest.csv')]
    order = [x for x in rows[1][1:] if x]
    st = [mmss(x) for x in rows[2][1:] if x]; en = [mmss(x) for x in rows[3][1:] if x]
    return {o: (a, b) for o, a, b in zip(order, st, en)}
def chest_start(s, ecg, search_s=400):
    raw = pd.read_csv(f'{D}/{s}/{s}_respiban.txt', sep='\t', comment='#', header=None, usecols=[2],
                      dtype=np.float64, nrows=len(ecg) + 700 * search_s).values[:, 0]
    for L in range(700 * search_s):
        a = raw[L:L + 5]
        if np.ptp(a) == 0: continue
        k = np.polyfit(a, ecg[:5], 1)
        if np.abs(np.polyval(k, raw[L:L + 2000]) - ecg[:2000]).max() < 1e-6:
            return L / 700
    raise ValueError(s)
wins = {ov: pd.read_csv(f'windows_{ov}.csv') for ov in ['ov0', 'ov50']}
subj, wrows = [], []
for s in OFF:
    with open(f'{D}/{s}/{s}.pkl', 'rb') as fh:
        p = pickle.load(fh, encoding='latin1')
    wp = np.asarray(p['signal']['wrist']['EDA']).ravel(); lab = np.asarray(p['label']).ravel()
    e = pd.read_csv(f'{D}/{s}/{s}_E4_Data/EDA.csv', header=None, skiprows=2).values[:, 0]
    L = next(L for L in range(len(e) - len(wp) + 1) if np.abs(e[L:L + len(wp)] - wp).max() < 1e-9)
    off_official = L / 4                       # s into the E4 record where the official files start
    c0s = chest_start(s, np.asarray(p['signal']['chest']['ECG']).ravel())   # s into the chest recording
    q = quest(s); r = dict(subject=s, off_paper=OFF[s]['xcorr'], off_official=off_official, pkl_start_in_chest_clock=c0s)
    for c, k in LAB.items():
        idx = np.where(lab == k)[0]; a, b = c0s + idx[0] / 700, c0s + (idx[-1] + 1) / 700
        r[f'{c}_start_diff'] = a - q[c][0]          # official start minus quest start (chest clock)
        r[f'{c}_end_diff'] = b - q[c][1]            # official end minus quest end
    # E4 time of the chest-clock origin under our alignment minus under the official files
    r['alignment_diff_s'] = OFF[s]['xcorr'] - (off_official - c0s)
    subj.append(r)
    for ov, w in wins.items():
        for _, row in w[w.subject == s].iterrows():
            c0 = row.t - off_official
            seg = lab[int(round(c0 * 700)):int(round((c0 + 60) * 700))]
            wrows.append(dict(overlap=ov, subject=s, cond=row.cond, t=row.t, y=row.y,
                              frac_official=float((seg == LAB[row.cond]).mean())))
S = pd.DataFrame(subj); W = pd.DataFrame(wrows)
S.to_csv('label_check_subjects.csv', index=False); W.to_csv('label_check_windows.csv', index=False)
pd.set_option('display.width', 200)
print(S.round(2).to_string(index=False))
print('alignment difference vs official (s): mean %.2f, SD %.2f, max |.| %.2f'
      % (S.alignment_diff_s.mean(), S.alignment_diff_s.std(), S.alignment_diff_s.abs().max()))
for c in LAB:
    print(c, 'official start later by %.2f s (range %.2f to %.2f), end earlier by %.2f s (range %.2f to %.2f)'
          % (S[f'{c}_start_diff'].mean(), S[f'{c}_start_diff'].min(), S[f'{c}_start_diff'].max(),
             -S[f'{c}_end_diff'].mean(), -S[f'{c}_end_diff'].max(), -S[f'{c}_end_diff'].min()))
for ov in wins:
    w = W[W.overlap == ov]; out = w[w.frac_official < 1]
    print(ov, 'windows fully inside official labels: %d of %d; partly outside: %d (stress %d); min fraction %.3f'
          % ((w.frac_official == 1).sum(), len(w), len(out), int(out.y.sum()), w.frac_official.min()))
