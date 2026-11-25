# Per-participant plot and normalization plot, now including the temperature model.
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# grayscale: series are told apart by marker shape and line style
BLUE, ORANGE, AQUA = '#000000', '#5a5a5a', '#a6a6a6'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})

# per participant
r = pd.read_csv('results_ov0.csv'); c = r[(r.split == 'LOSO') & (r.prep == 'train')]
e = pd.read_csv('ext_results_ov0.csv'); e = e[e.norm == 'P8']
a = c[(c.fset == 'F1') & (c.clf == 'KNN')].set_index('fold').f1 * 100
b = c[(c.fset == 'F4') & (c.clf == 'LR')].set_index('fold').f1 * 100
t = e[(e.fset == 'F4+T') & (e.clf == 'LR')].set_index('fold').f1 * 100
assert (e[(e.fset == 'F4') & (e.clf == 'LR')].set_index('fold').f1 * 100 - b).abs().max() < 1e-9
o = b.sort_values().index
fig, ax = plt.subplots(figsize=(7.2, 3.4))
import numpy as np
for i, sb in enumerate(o):
    ax.plot([i - 0.18, i, i + 0.18], [a[sb], b[sb], t[sb]], color=GRID, lw=1.5, zorder=1)
for dx, y, col, mk, s, lab in [(-0.18, a, BLUE, 'o', 38, 'Statistical + KNN'),
                               (0, b, AQUA, '^', 46, 'EDA + heart rate + LR'),
                               (0.18, t, ORANGE, 's', 34, 'EDA + heart rate + temperature + LR')]:
    ax.scatter(np.arange(len(o)) + dx, y[o], color=col, marker=mk, s=s, zorder=3, edgecolor='black', linewidth=0.7, label=lab)
ax.set_xticks(range(len(o))); ax.set_xticklabels(o, fontsize=8, color=INK2)
ax.set_ylabel('Macro-F1 (%)'); ax.set_ylim(30, 104)
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5,
          handletextpad=0.3, columnspacing=1.2)
ax.set_title('Per-subject macro-F1 under the clean protocol (P8), sorted by the EDA + heart-rate model',
             loc='left', fontsize=9.5, color=INK, pad=22)
fig.tight_layout(); fig.savefig('fig2_subjects.png', dpi=300)

# normalization
n = pd.read_csv('norm_results_ov0_late.csv')
m = n.groupby(['fset', 'norm']).f1.mean().unstack() * 100
x = pd.concat([pd.read_csv('ext_results_ov0.csv'), pd.read_csv('ext_session_ov0.csv')])
x = x[(x.fset == 'F4+T') & x.clf.isin(['SVM', 'KNN', 'RF', 'LR']) & x.norm.isin(['none', 'calib', 'session'])]
m.loc['F5'] = x.groupby('norm').f1.mean() * 100
order = ['F1', 'F2_cleanAE', 'F3', 'F4', 'F5']
names = ['Statistical\n(5)', 'Autoencoder\n(16)', 'Extended EDA\n(12)', 'EDA + heart rate\n(15)',
         'EDA + heart rate\n+ temperature (19)']
conds = [('none', 'No normalization', BLUE, 'o'),
         ('calib', 'Rest calibration (5 min, settled)', AQUA, '^'),
         ('session', 'Session z-score (offline upper reference)', ORANGE, 's')]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, f in enumerate(order):
    ax.plot([i, i], [m.loc[f].min(), m.loc[f].max()], color=GRID, lw=2, zorder=1)
for cnd, lab, col, mk in conds:
    ax.scatter(range(len(order)), [m.loc[f, cnd] for f in order], color=col, marker=mk, s=55, zorder=3,
               edgecolor='black', linewidth=0.7, label=lab)
    for i, f in enumerate(order):
        ax.annotate(f'{m.loc[f, cnd]:.1f}', (i, m.loc[f, cnd]), xytext=(9, 0), textcoords='offset points',
                    va='center', fontsize=7.5, color=INK2)
ax.set_xticks(range(len(order))); ax.set_xticklabels(names, color=INK2, fontsize=8)
ax.set_xlim(-0.5, len(order) - 0.4); ax.set_ylim(50, 100)
ax.set_ylabel('Macro-F1 (%), mean of 4 classifiers')
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5,
          handletextpad=0.3, columnspacing=1.2)
ax.set_title('Per-participant normalization under the clean protocol (LOSO, no overlap)',
             loc='left', fontsize=9.5, color=INK, pad=22)
fig.tight_layout(); fig.savefig('fig3_normalization.png', dpi=300)
print(m.loc[order, ['none', 'calib', 'session']].round(1))
