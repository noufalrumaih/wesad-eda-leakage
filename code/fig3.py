import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
n = pd.read_csv('norm_results_ov0_late.csv')
m = n.groupby(['fset', 'norm']).f1.mean().unstack() * 100
order = ['F1', 'F2_cleanAE', 'F3', 'F4']
names = ['Statistical (5)', 'Autoencoder (16)', 'Extended EDA (12)', 'EDA + heart rate (15)']
conds = [('none', 'No normalization', BLUE, 'o'),
         ('calib', 'Rest calibration (5 min, settled)', AQUA, '^'),
         ('session', 'Session z-score (offline upper reference)', ORANGE, 's')]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for i, f in enumerate(order):
    ax.plot([i, i], [m.loc[f].min(), m.loc[f].max()], color=GRID, lw=2, zorder=1)
for c, lab, col, mk in conds:
    ax.scatter(range(4), [m.loc[f, c] for f in order], color=col, marker=mk, s=55, zorder=3,
               edgecolor='white', linewidth=1.2, label=lab)
    for i, f in enumerate(order):
        ax.annotate(f'{m.loc[f, c]:.1f}', (i, m.loc[f, c]), xytext=(9, 0), textcoords='offset points',
                    va='center', fontsize=7.5, color=INK2)
ax.set_xticks(range(4))
ax.set_xticklabels(names, color=INK2)
ax.set_xlim(-0.5, 3.6)
ax.set_ylim(50, 100)
ax.set_ylabel('Macro-F1 (%), mean of 4 classifiers')
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5,
          handletextpad=0.3, columnspacing=1.2)
ax.set_title('Per-participant normalization under the clean protocol (LOSO, no overlap)',
             loc='left', fontsize=9.5, color=INK, pad=22)
fig.tight_layout()
fig.savefig('fig3_normalization.png', dpi=300)
print(m.round(1))
