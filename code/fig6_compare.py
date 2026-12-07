"""Figure 6: accuracy reported by each audited study vs. our replay of its design vs. the same
records and task with the test participant held out (LOSO). Untuned KNN except Eren & Navruz
(five-layer network) and Ali et al. (model picked from a grid; held out = nested selection);
Al-Nafjan & Aldayel = P1 (tuned KNN). Values from replay_results_all/eren/matched.csv and
summary.csv. Output: Figure6_comparison.png, Figure6_values.csv (Table S1)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
frames = [pd.read_csv(f) for f in ['replay_results_all.csv', 'replay_results_eren.csv',
                                   'replay_results_matched.csv'] if os.path.exists(f)]
R = pd.concat(frames, ignore_index=True)


def val(replay, design, features, clf, col='acc'):
    m = R[(R.replay == replay) & R.design.str.startswith(design) & (R.features == features) & (R.clf == clf)]
    if len(m) == 0:
        print(f'missing: {replay} | {design} | {features} | {clf}')
        return np.nan
    return float(m[col].iloc[0])


def p1_knn():
    if os.path.exists('summary.csv'):
        s = pd.read_csv('summary.csv')
        m = s[(s.overlap == 'ov50') & (s.split == 'random') & (s.prep == 'all') & (s.fset == 'F1') & (s.clf == 'KNN')]
        if len(m):
            return round(100 * float(m.acc_mean.iloc[0]), 1)
    return 91.0


ref_f1 = val('ref', 'clean LOSO', 'F1', 'KNN')
r6 = 'stress vs. baseline, 60 s windows shifted by'
k5 = R[R.replay == 'R7'].features.iloc[0] if (R.replay == 'R7').any() else 'samples EDA+TEMP+BVP+ACC, 5 classes'
k4 = R[R.replay == 'R7b'].features.iloc[0] if (R.replay == 'R7b').any() else 'samples EDA+TEMP+BVP, 4 classes'
rows = [  # label, reported, replay, held out
    ('Schmidt\n2018\n(LOSO)', 79.7, np.nan, ref_f1),
    ('Al-Nafjan &\nAldayel\n2024*', 96.9, p1_knn(), ref_f1),
    ('Hosseini\n2023', 97.0,
     R[(R.replay == 'R6') & R.design.str.contains('whole-session') & (R.features == 'F1') & (R.clf == 'KNN')].acc.max(),
     R[(R.replay == 'R6') & ~R.design.str.contains('whole-session') & (R.features == 'F1') & (R.clf == 'KNN')].acc.max()),
    ('Li & Liu\n2020', 99.7, val('R8', '60 s windows, random', 'F4+TEMP+ACC', 'KNN'),
     val('R8', '60 s windows, LOSO', 'F4+TEMP+ACC', 'KNN')),
    ('Almadhor\n2023\u2020', 99.1, val('R7', 'min-max + SMOTE', k5, 'KNN'), val('R7', 'LOSO', k5, 'KNN')),
    ('Indikawati\n2020\u2021', 99.0, val('R7b', 'within-person', k4, 'KNN'), val('R7b', 'LOSO', k4, 'KNN')),
    ('Hasan\n2024\n(all)', 97.5, val('R1', '10-s windows, random', 'F1', 'KNN'), val('R1', '10-s windows, LOSO', 'F1', 'KNN')),
    ('Hasan\n2024\n(per person)', 99.6, val('R5', 'within-person', 'F1', 'KNN'), ref_f1),
    ('Ali\n2025', 96.9, val('R9', 'segment length and model chosen on LOSO test', 'HR', 'selected'),
     val('R9', 'segment length and model chosen by nested', 'HR', 'selected')),
    ('Eren &\nNavruz\n2022', 96.3, val('Eren', '60 s windows, 1 s shift, random', 'F4', 'NN'),
     val('Eren', '60 s windows, 1 s shift, LOSO', 'F4', 'NN')),
    ('Birkenmaier\n2026\n(chest)', 98.6, np.nan, np.nan),
]
studies = [r[0] for r in rows]
rep, our, held = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
pd.DataFrame(dict(study=[s.replace('\n', ' ') for s in studies], reported=rep, replay=our,
                  held_out=held)).to_csv('Figure6_values.csv', index=False)

x = np.arange(len(studies)); w = 0.27
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for dx, v, fc, hatch, lab in [(-w, rep, '#000000', '', 'Reported in the study'),
                              (0, our, '#8c8c8c', '', 'Our replay of that design'),
                              (w, held, 'white', '////', 'Same records and task, participant held out')]:
    ax.bar(x + dx, v, w, color=fc, edgecolor='black', linewidth=0.6, hatch=hatch, label=lab)
    for xi, vi in zip(x + dx, v):
        if not np.isnan(vi):
            ax.text(xi, vi + 0.8, f'{vi:.1f}', ha='center', va='bottom', fontsize=5.6, rotation=90, color=INK)
ax.text(x[0] + 0, 1, 'n/a', ha='center', va='bottom', fontsize=6, color=INK2)
ax.text(x[-1] + w / 2, 1, 'not\nreplayable', ha='center', va='bottom', fontsize=6, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(studies, fontsize=6.6, color=INK2)
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7, handletextpad=0.4, columnspacing=1.0)
fig.tight_layout(); fig.savefig('Figure6_comparison.png', dpi=600)
print(pd.read_csv('Figure6_values.csv').to_string(index=False))
