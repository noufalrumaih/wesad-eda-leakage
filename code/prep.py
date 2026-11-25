# Builds the 60 s windows and the hand-crafted features (F1, F3, F4) from the raw E4 csv files.
# Condition times come from SX_quest.csv (chest clock) and are shifted to the E4 clock with
# the offsets in offsets.json (from sync_all.py).
import os
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks

D = os.environ.get('WESAD_DIR', 'WESAD')  # folder with S2 ... S17
SUBS = ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11',
        'S13', 'S14', 'S15', 'S16', 'S17']
WIN = 60  # seconds
FS_EDA, FS_BVP = 4, 64
COND = {'Base': 0, 'Fun': 0, 'TSST': 1}  # 1 = stress, 0 = non-stress
OFF = json.load(open('offsets.json'))


def mmss(v):
    v = float(v)
    m = int(v)
    return m * 60 + round((v - m) * 100)


def quest(s):
    rows = [l.strip().split(';') for l in open(f'{D}/{s}/{s}_quest.csv')]
    order = [x for x in rows[1][1:] if x]
    start = [mmss(x) for x in rows[2][1:] if x]
    end = [mmss(x) for x in rows[3][1:] if x]
    return [(o, a, b) for o, a, b in zip(order, start, end)]


def load(s, name):
    f = f'{D}/{s}/{s}_E4_Data/{name}.csv'
    return pd.read_csv(f, header=None, skiprows=2).values[:, 0].astype(float)


def eda_feats(w, fs=FS_EDA):
    f = {}
    f['mean'], f['std'] = w.mean(), w.std()
    f['min'], f['max'] = w.min(), w.max()
    f['ptp'] = w.max() - w.min()
    return f


def eda_ext(w, tonic, fs=FS_EDA):
    t = np.arange(len(w)) / fs
    f = {}
    f['slope'] = np.polyfit(t, w, 1)[0]
    d = np.diff(w) * fs
    f['d1_mean_abs'] = np.abs(d).mean()
    f['d1_std'] = d.std()
    f['tonic_mean'] = tonic.mean()
    ph = w - tonic
    f['phasic_std'] = ph.std()
    pk, pr = find_peaks(ph, prominence=0.01)
    f['scr_count'] = len(pk)
    f['scr_amp_mean'] = pr['prominences'].mean() if len(pk) else 0.0
    return f


def hr_feats(b, fs=FS_BVP):
    pk, _ = find_peaks(b, distance=int(0.33 * fs))
    ibi = np.diff(pk) / fs
    ibi = ibi[(ibi > 0.33) & (ibi < 1.5)]
    f = {}
    if len(ibi) < 5:
        f['hr_mean'] = f['sdnn'] = f['rmssd'] = np.nan
    else:
        f['hr_mean'] = 60 / ibi.mean()
        f['sdnn'] = ibi.std() * 1000
        f['rmssd'] = np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000
    return f


def build(stride):
    lp = butter(4, 1.0, 'low', fs=FS_EDA, output='sos')
    lpt = butter(2, 0.05, 'low', fs=FS_EDA, output='sos')
    bp = butter(3, [0.7, 3.5], 'band', fs=FS_BVP, output='sos')
    rows, raws = [], []
    for s in SUBS:
        off = OFF[s]['xcorr']
        eda = load(s, 'EDA')
        eda = sosfiltfilt(lp, eda)
        eda = pd.Series(eda).rolling(4, center=True, min_periods=1).mean().values
        tonic = sosfiltfilt(lpt, eda)
        bvp = sosfiltfilt(bp, load(s, 'BVP'))
        for cond, a, b in quest(s):
            if cond not in COND:
                continue
            t0, t1 = off + a, off + b
            k = 0
            while t0 + k * stride + WIN <= t1:
                ts = t0 + k * stride
                i0 = int(round(ts * FS_EDA))
                w = eda[i0:i0 + WIN * FS_EDA]
                tw = tonic[i0:i0 + WIN * FS_EDA]
                j0 = int(round(ts * FS_BVP))
                bw = bvp[j0:j0 + WIN * FS_BVP]
                if len(w) == WIN * FS_EDA and len(bw) == WIN * FS_BVP:
                    r = {'subject': s, 'cond': cond, 'y': COND[cond], 't': ts}
                    r.update(eda_feats(w))
                    r.update(eda_ext(w, tw))
                    r.update(hr_feats(bw))
                    rows.append(r)
                    raws.append(w)
                k += 1
    df = pd.DataFrame(rows)
    return df, np.array(raws)


if __name__ == '__main__':
    for name, stride in [('ov50', 30), ('ov0', 60)]:
        df, raw = build(stride)
        df.to_csv(f'windows_{name}.csv', index=False)
        np.save(f'raw_{name}.npy', raw)
        print(name, df.shape, df.y.value_counts().to_dict(),
              'NaN HR rows:', int(df.hr_mean.isna().sum()))
        print(df.groupby('subject').y.agg(['count', 'sum']).T.to_string())
