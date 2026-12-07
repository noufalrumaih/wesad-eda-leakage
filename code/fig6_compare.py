"""Figure 6: accuracy reported by audited studies vs. our replay of the same design vs. the
same data with the test participant held out (LOSO). Values: Table S1 / replay_results_all.csv."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
studies = ['Schmidt\n2018\n(LOSO)', 'Al-Nafjan &\nAldayel 2024*', 'Hosseini\n2023', 'Hasan 2024\n(all)',
           'Hasan 2024\n(per person)', 'Almadhor\n2023\u2020', 'Birkenmaier\n2026\n(chest)']
rep = [79.7, 96.9, 97.0, 97.5, 99.6, 99.1, 98.6]
our = [np.nan, 91.0, 87.9, 84.3, 95.0, 98.0, np.nan]
held = [70.6, 70.6, 70.1, 69.6, 70.1, 59.3, np.nan]
x = np.arange(len(studies)); w = 0.26
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for dx, v, fc, hatch, lab in [(-w, rep, '#000000', '', 'Reported in the study'),
                              (0, our, '#8c8c8c', '', 'Our replay of that design'),
                              (w, held, 'white', '////', 'Same data, participant held out')]:
    b = ax.bar(x + dx, v, w, color=fc, edgecolor='black', linewidth=0.7, hatch=hatch, label=lab)
    for xi, vi in zip(x + dx, v):
        if not np.isnan(vi):
            ax.text(xi, vi + 0.8, f'{vi:.1f}', ha='center', va='bottom', fontsize=6.3, rotation=90, color=INK)
for xi, s in [(x[0], 'n/a'), (x[-1], 'not\nreplayable')]:
    ax.text(xi if s == 'n/a' else xi + w / 2, 52, s, ha='center', va='bottom', fontsize=6.3, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(studies, fontsize=7.5, color=INK2)
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(50, 108); ax.set_yticks(range(50, 101, 10))
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5, handletextpad=0.4, columnspacing=1.2)
fig.tight_layout(); fig.savefig('fig6_compare.png', dpi=600)
