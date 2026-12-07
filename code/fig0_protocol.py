"""Study-protocol diagram (new Figure 1)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# grayscale: stages differ only by fill shade
INK, INK2, LINE = '#000000', '#262626', '#404040'
FILL = {'data': '#ffffff', 'feat': '#f0f0f0', 'eval': '#dcdcdc', 'out': '#c8c8c8'}
EDGE = {'data': '#000000', 'feat': '#000000', 'eval': '#000000', 'out': '#000000'}
plt.rcParams.update({'font.family': 'DejaVu Sans'})

W, H = 6.2, 5.42
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(-2, 86); ax.axis('off')

def box(x, y, w, h, kind, num, title, lines, fs=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6',
                                fc=FILL[kind], ec=EDGE[kind], lw=1.1))
    ax.text(x + 2, y + h - 2.2, f'{num}  {title}', ha='left', va='top', fontsize=8.2, fontweight='bold', color=INK)
    ax.text(x + 2, y + h - 6.4, '\n'.join(lines), ha='left', va='top', fontsize=fs, color=INK2, linespacing=1.35)

def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, color=LINE, lw=1.1,
                                 shrinkA=0, shrinkB=0))

# Row 1: data
r1y, r1h = 66, 19
box(1, r1y, 31, r1h, 'data', '1', 'Data', ['WESAD, 15 participants', 'Empatica E4 (wrist):', 'EDA 4 Hz, BVP 64 Hz,', 'skin temperature 4 Hz*'])
box(34.5, r1y, 31, r1h, 'data', '2', 'Labels', ['Stress: TSST', 'Non-stress: baseline and', '   amusement', 'Aligned to E4 clock (≤ 4 s)'])
box(68, r1y, 31, r1h, 'data', '3', 'Windows', ['60 s, inside one condition', '50% overlap: 1077 windows', '0% overlap: 550 windows', '(30% stress)'])
arrow(32, r1y + r1h / 2, 34.5, r1y + r1h / 2); arrow(65.5, r1y + r1h / 2, 68, r1y + r1h / 2)

# Row 2: features
r2y, r2h = 46, 16
box(1, r2y, 98, r2h, 'feat', '4', 'Feature sets', [], fs=7.4)
col1 = ['F1  Statistical: mean, SD, min, max, range (5)', 'F2  Autoencoder bottleneck, 14 layers (16)', 'F3  F1 + slope, derivative, tonic, SCRs (12)']
col2 = ['F4  F3 + heart rate, SDNN, RMSSD from BVP (15)', 'F5  F4 + skin temperature (19)*', 'F6  F5 + EDA spectral power (23)*']
ax.text(3, r2y + r2h - 6.4, '\n'.join(col1), ha='left', va='top', fontsize=7.4, color=INK2, linespacing=1.55)
ax.text(51, r2y + r2h - 6.4, '\n'.join(col2), ha='left', va='top', fontsize=7.4, color=INK2, linespacing=1.55)
arrow(83.5, r1y, 83.5, r2y + r2h)

# Row 3: evaluation
r3y, r3h = 19.5, 22.5
box(1, r3y, 31, r3h, 'eval', '5', 'Leakage ablation', ['2 × 2 × 2 = P1–P8', 'Split: random 80:20 (×10)', '   vs. leave-one-subject-out', 'Scaling + SMOTE: before', '   split vs. training only', 'Overlap: 50% vs. 0%'])
box(34.5, r3y, 31, r3h, 'eval', '6', 'Classifiers', ['SVM, KNN, RF, LR', '+ HGB, MLP*', 'Hyperparameters tuned in', 'inner 5-fold CV (grouped', 'by subject under LOSO),', 'scored by macro-F1'])
box(68, r3y, 31, r3h, 'eval', '7', 'Normalization (P8)', ['None', '5-min rest calibration:', '   start or end of baseline', 'Session z-score', '   (offline upper reference)'])
arrow(16.5, r2y, 16.5, r3y + r3h)
arrow(32, r3y + r3h / 2, 34.5, r3y + r3h / 2); arrow(65.5, r3y + r3h / 2, 68, r3y + r3h / 2)

# Row 4: outputs
r4y, r4h = 3.6, 12.6
box(1, r4y, 98, r4h, 'out', '8', 'Outputs per held-out participant or seed', [
    'Accuracy, macro-F1, balanced accuracy, stress recall and precision, ROC AUC  ·  Wilcoxon signed-rank',
    'tests with Holm correction  ·  permutation importance (random forest)'])
arrow(50, r3y, 50, r4y + r4h)
ax.text(1, -0.6, '* Further analysis, run under P8 only.', fontsize=7, color=INK2, ha='left', va='bottom', style='italic')
fig.savefig('fig0_protocol.png', dpi=600)
print('ok')
