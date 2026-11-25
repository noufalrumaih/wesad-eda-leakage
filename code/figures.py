import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# grayscale: series are told apart by marker shape and line style
BLUE, ORANGE, AQUA = '#000000', '#5a5a5a', '#a6a6a6'
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white'})

s = pd.read_csv('summary.csv')
order = [('random', 'all', 'ov50'), ('random', 'all', 'ov0'), ('random', 'train', 'ov50'),
         ('random', 'train', 'ov0'), ('LOSO', 'all', 'ov50'), ('LOSO', 'all', 'ov0'),
         ('LOSO', 'train', 'ov50'), ('LOSO', 'train', 'ov0')]
labels = ['P1\nRandom\nPre-split\n50%', 'P2\nRandom\nPre-split\n0%',
          'P3\nRandom\nTrain\n50%', 'P4\nRandom\nTrain\n0%',
          'P5\nLOSO\nPre-split\n50%', 'P6\nLOSO\nPre-split\n0%',
          'P7\nLOSO\nTrain\n50%', 'P8\nLOSO\nTrain\n0%']
series = [('F1', 'KNN', 'Statistical + KNN (original pipeline)', BLUE, 'o', '-'),
          ('F2_cleanAE', 'KNN', 'Autoencoder + KNN', ORANGE, 's', '--'),
          ('F4', 'RF', 'EDA + heart rate + RF', AQUA, '^', '-')]

fig, ax = plt.subplots(figsize=(7.2, 3.9))
x = range(len(order))
for fs, cl, name, col, mk, ls in series:
    d = s[(s.fset == fs) & (s.clf == cl)].set_index(['split', 'prep', 'overlap'])
    y = [d.loc[o, 'f1_mean'] * 100 for o in order]
    ax.plot(x, y, color=col, lw=2, ls=ls, marker=mk, ms=7, mec='black', mew=0.8, zorder=3)
    ax.annotate(f'{y[0]:.1f} → {y[-1]:.1f}  {name}', (7, y[-1]), xytext=(8, 0), textcoords='offset points',
                ha='left', va='center', color=INK, fontsize=8)
ax.axvspan(3.5, 7.5, color='#eeeeee', zorder=0, lw=0)
ax.text(1.5, 101, 'Random 80:20 split (window-wise)', ha='center', color=INK2, fontsize=8)
ax.text(5.5, 101, 'Leave-one-subject-out', ha='center', color=INK2, fontsize=8)
ax.set_xticks(list(x))
ax.set_xticklabels(labels, fontsize=7, color=INK2)
ax.set_ylim(45, 104)
ax.set_xlim(-0.6, 7.4)
ax.set_ylabel('Macro-F1 (%)')
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.set_title('Macro-F1 falls as each leakage source is removed (P1 = original protocol, P8 = clean)',
             loc='left', fontsize=9.5, color=INK)
fig.tight_layout()
fig.subplots_adjust(right=0.62)
fig.savefig('fig1_protocols.png', dpi=300)

# Figure 2: per-subject macro-F1 under the clean protocol
r = pd.concat([pd.read_csv('results_ov50.csv'), pd.read_csv('results_ov0.csv')])
c = r[(r.overlap == 'ov0') & (r.split == 'LOSO') & (r.prep == 'train')]
a = c[(c.fset == 'F1') & (c.clf == 'KNN')].set_index('fold').f1 * 100
b = c[(c.fset == 'F4') & (c.clf == 'LR')].set_index('fold').f1 * 100
o = b.sort_values().index
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for i, sb in enumerate(o):
    ax.plot([i, i], [a[sb], b[sb]], color=GRID, lw=2, zorder=1)
ax.scatter(range(len(o)), a[o], color=BLUE, marker='o', s=40, zorder=3, edgecolor='white',
           linewidth=1.2, label='Statistical + KNN')
ax.scatter(range(len(o)), b[o], color=AQUA, marker='^', s=48, zorder=3, edgecolor='white',
           linewidth=1.2, label='EDA + heart rate + LR')
ax.set_xticks(range(len(o)))
ax.set_xticklabels(o, fontsize=8, color=INK2)
ax.set_ylabel('Macro-F1 (%)')
ax.set_ylim(30, 104)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
ax.set_title('Per-subject macro-F1 under the clean protocol (P8), sorted by the EDA + heart-rate model',
             loc='left', fontsize=9.5, color=INK, pad=22)
fig.tight_layout()
fig.savefig('fig2_subjects.png', dpi=300)
print('ok')
