# Temperature + EDA band features for the same windows as windows_<ov>.csv (same row order).
import os
import numpy as np
import pandas as pd
from scipy.signal import welch, detrend

D = os.environ.get('WESAD_DIR', 'WESAD')
FS, WIN = 4, 60
BANDS = {'eda_bp_vlf': (0.045, 0.15), 'eda_bp_lf': (0.15, 0.25), 'eda_bp_hf': (0.25, 0.4)}


def temp_series(s):
    x = pd.read_csv(f'{D}/{s}/{s}_E4_Data/TEMP.csv', header=None, skiprows=2).values[:, 0].astype(float)
    x[(x < 20) | (x > 40)] = np.nan  # junk values at start-up (e.g. 382)
    return pd.Series(x).interpolate(limit_direction='both').values


for ov in ['ov50', 'ov0']:
    df = pd.read_csv(f'windows_{ov}.csv'); raw = np.load(f'raw_{ov}.npy')
    T = {s: temp_series(s) for s in df.subject.unique()}
    rows = []
    for i, r in df.iterrows():
        i0 = int(round(r.t * FS)); w = T[r.subject][i0:i0 + WIN * FS]
        assert len(w) == WIN * FS
        tt = np.arange(len(w)) / FS / 60
        f = dict(temp_mean=w.mean(), temp_std=w.std(), temp_slope=np.polyfit(tt, w, 1)[0], temp_ptp=np.ptp(w))
        fr, p = welch(detrend(raw[i]), fs=FS, nperseg=120)
        tot = p[(fr >= 0.045) & (fr <= 0.4)].sum() + 1e-12
        for k, (a, b) in BANDS.items():
            f[k] = np.log(p[(fr >= a) & (fr < b)].sum() + 1e-12)
        f['eda_symp_frac'] = p[(fr >= 0.045) & (fr < 0.25)].sum() / tot
        rows.append(f)
    ext = pd.DataFrame(rows)
    out = pd.concat([df, ext], axis=1)
    out.to_csv(f'windows_{ov}_ext.csv', index=False)
    print(ov, out.shape, 'NaN:', int(out.isna().sum().sum()))
    print(out.groupby('cond')[list(ext.columns)].mean().round(3).to_string())
