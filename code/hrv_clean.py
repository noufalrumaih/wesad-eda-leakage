# Cleaner heart-rate features from wrist BVP for the existing windows (same rows as windows_<ov>.csv):
# peaks need a minimum prominence, inter-beat intervals (IBIs) must lie in 0.33-1.5 s and within 20% of the
# window's median IBI, and HRV is only computed when valid IBIs cover >= 60% of the window.
# Also the SD of the accelerometer magnitude per window, as a motion indicator.
import os, numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
D = os.environ.get('WESAD_DIR', 'WESAD')
FSB, FSA, WIN = 64, 32, 60
bp = butter(3, [0.7, 3.5], 'band', fs=FSB, output='sos')
def load(s, name):
    return pd.read_csv(f'{D}/{s}/{s}_E4_Data/{name}.csv', header=None, skiprows=2).values.astype(float)
def feats(b):
    pk, _ = find_peaks(b, distance=int(0.33 * FSB), prominence=0.3 * np.std(b))
    ibi = np.diff(pk) / FSB
    ok = (ibi > 0.33) & (ibi < 1.5)
    if ok.sum() >= 3:
        ok &= np.abs(ibi - np.median(ibi[ok])) <= 0.2 * np.median(ibi[ok])
    v = ibi[ok]; cover = v.sum() / WIN
    f = dict(cov=cover, hr_mean_c=60 / v.mean() if len(v) >= 5 else np.nan)
    # successive differences only between consecutive accepted beats
    succ = np.diff(ibi)[(ok[1:] & ok[:-1])]
    f['sdnn_c'] = v.std() * 1000 if cover >= 0.6 else np.nan
    f['rmssd_c'] = np.sqrt(np.mean(succ ** 2)) * 1000 if cover >= 0.6 and len(succ) >= 5 else np.nan
    return f
for ov in ['ov0', 'ov50']:
    df = pd.read_csv(f'windows_{ov}.csv'); rows = []
    cache = {}
    for _, r in df.iterrows():
        s = r.subject
        if s not in cache:
            cache[s] = (sosfiltfilt(bp, load(s, 'BVP')[:, 0]), np.linalg.norm(load(s, 'ACC'), axis=1) / 64)
        bvp, acc = cache[s]
        j0 = int(round(r.t * FSB)); a0 = int(round(r.t * FSA))
        f = feats(bvp[j0:j0 + WIN * FSB]); f['acc_sd'] = acc[a0:a0 + WIN * FSA].std()
        rows.append(f)
    out = pd.concat([df, pd.DataFrame(rows)], axis=1)
    out.to_csv(f'windows_{ov}_hrv.csv', index=False)
    print(ov, 'windows', len(out), 'HRV missing:', round(out.rmssd_c.isna().mean() * 100, 1), '%')
    print(out.groupby('cond')[['rmssd', 'rmssd_c', 'sdnn', 'sdnn_c', 'hr_mean', 'hr_mean_c', 'cov', 'acc_sd']].median().round(3).to_string())
    print('missing by cond %:', (out.groupby('cond').rmssd_c.apply(lambda x: x.isna().mean()) * 100).round(1).to_dict())
    print('corr hr_mean vs hr_mean_c:', round(out[['hr_mean', 'hr_mean_c']].corr().iloc[0, 1], 3))
