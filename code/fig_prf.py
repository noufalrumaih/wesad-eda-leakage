# Figure 3: accuracy / recall / precision / macro-F1 under P8, bars with the values in a table underneath.
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# four gray shades (dark -> light)
SH = ['#1a1a1a', '#5c5c5c', '#9e9e9e', '#d4d4d4']
INK, INK2, GRID, EDGE = '#0b0b0b', '#52514e', '#e4e3df', '#bdbdbd'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.edgecolor': INK2, 'ytick.color': INK2})
x = pd.read_csv('results_ov0_P8_prf.csv')
m = x.groupby(['fset', 'clf'])[['acc', 'rec_stress', 'prec', 'f1']].mean() * 100
FS = [('F1', 'F1 Statistical'), ('F2_cleanAE', 'F2 Autoencoder'), ('F3', 'F3 Extended EDA'), ('F4', 'F4 EDA + heart rate')]
CL = ['SVM', 'KNN', 'RF', 'LR']
MET = [('acc', 'Acc.'), ('rec_stress', 'Recall'), ('prec', 'Prec.'), ('f1', 'F1')]
cols = [(fs, k) for fs, _ in FS for k, _ in MET]
fig = plt.figure(figsize=(7.2, 3.9))
ax = fig.add_axes([0.075, 0.43, 0.915, 0.53])
n = len(cols); bw = 0.2
for j, c in enumerate(CL):
    ax.bar(np.arange(n) + (j - 1.5) * bw, [m.loc[(fs, c), k] for fs, k in cols], width=bw * 0.92,
           color=SH[j], zorder=3, edgecolor='white', linewidth=0.3)
ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20))
ax.set_yticklabels([f'{v}%' for v in range(0, 101, 20)])
ax.set_xticks([]); ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0); ax.set_axisbelow(True)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
for g in range(1, 4): ax.axvline(g * 4 - 0.5, color=EDGE, lw=0.8, zorder=1)
ax.tick_params(length=0)
# feature-set row and metric row, then the data table (one row per classifier)
hdr = ax.table(cellText=[[lab for _, lab in FS]], cellLoc='center', bbox=[0, -0.15, 1, 0.13])
met = ax.table(cellText=[[l for _, l in MET] * 4], cellLoc='center', bbox=[0, -0.28, 1, 0.13])
dat = ax.table(cellText=[[f'{m.loc[(fs, c), k]:.1f}' for fs, k in cols] for c in CL],
               rowLabels=CL, rowColours=SH, cellLoc='center', bbox=[0, -0.80, 1, 0.52])
for t, fs_ in [(hdr, 8), (met, 6.6), (dat, 6.6)]:
    t.auto_set_font_size(False); t.set_fontsize(fs_)
    for (r, cidx), cell in t.get_celld().items():
        cell.set_edgecolor(EDGE); cell.set_linewidth(0.5)
for (r, cidx), cell in hdr.get_celld().items(): cell.get_text().set_fontweight('bold')
for (r, cidx), cell in dat.get_celld().items():
    if cidx == -1:
        cell.get_text().set_color('white' if r < 2 else INK); cell.get_text().set_fontweight('bold')
        cell.set_width(0.06); cell.get_text().set_ha('center')
fig.savefig('fig_prf.png', dpi=300, facecolor='white')
print('ok')
