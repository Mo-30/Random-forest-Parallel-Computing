"""Phase 5 — Visualizations (MNIST, 8 figures)."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.optimize import curve_fit
from sklearn.metrics import confusion_matrix, f1_score

warnings.filterwarnings('ignore')

ROOT    = Path(__file__).parent
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
FIGURES.mkdir(exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    plt.style.use('seaborn-whitegrid')

matplotlib.rcParams.update({
    'font.family': 'serif', 'axes.titlesize': 13, 'axes.labelsize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'lines.linewidth': 2.0, 'lines.markersize': 7, 'grid.alpha': 0.4,
})

C_SERIAL   = '#4878CF'
C_PARALLEL = '#E87722'
C_BELOW    = '#CC3311'
C_IDEAL    = '#4daf4a'
C_SAVED    = '#9467bd'
DPI        = 300

# ── Load ──────────────────────────────────────────────────────────────────────
serial_df  = pd.read_csv(RESULTS / 'serial_results.csv')
par_df     = pd.read_csv(RESULTS / 'parallel_results.csv')
thr_df     = pd.read_csv(RESULTS / 'thread_sweep_results.csv')
summary_df = pd.read_csv(RESULTS / 'summary_table.csv')
thr_df['speedup']             = thr_df['speedup'].fillna(1.0)
thr_df['parallel_efficiency'] = thr_df['parallel_efficiency'].fillna(1.0)

y_test          = np.load(RESULTS / 'y_test.npy')
y_pred_serial   = np.load(RESULTS / 'y_pred_serial.npy')
y_pred_parallel = np.load(RESULTS / 'y_pred_parallel.npy')

print('All data loaded. Generating figures ...\n')

def save_fig(fig, stem):
    for ext in ['png', 'pdf']:
        fig.savefig(FIGURES / f'{stem}.{ext}', dpi=DPI, bbox_inches='tight')
    print(f'  [OK] {stem}.png + .pdf')

# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 — Training Time vs Number of Trees (line + error bands)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
x = serial_df['n_estimators'].values

ax.plot(x, serial_df['mean_train_time_s'], 'o-', color=C_SERIAL,  label='Serial  (n_jobs=1)')
ax.fill_between(x,
    serial_df['mean_train_time_s'] - serial_df['std_train_time_s'],
    serial_df['mean_train_time_s'] + serial_df['std_train_time_s'],
    alpha=0.18, color=C_SERIAL)

ax.plot(x, par_df['mean_train_time_s'], 's-', color=C_PARALLEL, label='Parallel (n_jobs=−1)')
ax.fill_between(x,
    par_df['mean_train_time_s'] - par_df['std_train_time_s'],
    par_df['mean_train_time_s'] + par_df['std_train_time_s'],
    alpha=0.18, color=C_PARALLEL)

for xi, ts, tp in zip(x, serial_df['mean_train_time_s'], par_df['mean_train_time_s']):
    ax.annotate(f'{ts:.1f}s', xy=(xi, ts), xytext=(0, 7),
                textcoords='offset points', ha='center', fontsize=7, color=C_SERIAL)
    ax.annotate(f'{tp:.1f}s', xy=(xi, tp), xytext=(0,-13),
                textcoords='offset points', ha='center', fontsize=7, color=C_PARALLEL)

ax.set_title('Training Time vs Number of Trees\n(MNIST, 10 000 training samples, 784 features)')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Mean Training Time (s)')
ax.set_xticks(x); ax.legend(loc='upper left')
plt.tight_layout()
save_fig(fig, 'fig1_training_time_vs_estimators')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 — Speedup vs Number of Trees (bar chart)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
speedups = summary_df['speedup'].values
colors   = [C_BELOW if s < 1.0 else C_PARALLEL for s in speedups]
bars     = ax.bar(range(len(x)), speedups, color=colors, edgecolor='white', linewidth=0.8)
ax.axhline(1.0, color='gray', linestyle='--', linewidth=1.5, label='No-speedup baseline (1.0×)')

for bar, s in zip(bars, speedups):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f'{s:.2f}×', ha='center', va='bottom', fontsize=9, fontweight='bold')

n_cores = int(par_df['n_jobs_used'].iloc[0])
ax.set_title(f'Speedup: Parallel vs Serial\n(on {n_cores}-core machine, MNIST)')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Speedup  (Serial time / Parallel time)')
ax.set_xticks(range(len(x))); ax.set_xticklabels(x); ax.legend()
plt.tight_layout()
save_fig(fig, 'fig2_speedup_vs_estimators')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 — Accuracy Comparison (grouped bar)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
xi = np.arange(len(summary_df)); w = 0.35
ax.bar(xi - w/2, summary_df['serial_accuracy_pct'],   w,
       label='Serial (n_jobs=1)',   color=C_SERIAL,   edgecolor='white')
ax.bar(xi + w/2, summary_df['parallel_accuracy_pct'], w,
       label='Parallel (n_jobs=−1)', color=C_PARALLEL, edgecolor='white')

all_acc = list(summary_df['serial_accuracy_pct']) + list(summary_df['parallel_accuracy_pct'])
ax.set_ylim(max(0, min(all_acc) - 3), min(100, max(all_acc) + 3))

mean_delta = summary_df['accuracy_delta_pct'].mean()
ax.text(0.98, 0.05,
        f'Mean accuracy difference: {mean_delta:.3f}%\nIdentical train/test split  RANDOM_STATE=42',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.9))

ax.set_title('Test Accuracy: Serial vs Parallel (MNIST)')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Test Accuracy (%)')
ax.set_xticks(xi); ax.set_xticklabels(summary_df['n_estimators'].values); ax.legend()
plt.tight_layout()
save_fig(fig, 'fig3_accuracy_comparison')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 — Speedup vs Thread Count (dual axis)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(7, 4))
ax2      = ax1.twinx()
threads  = thr_df['n_jobs'].values
speedups = thr_df['speedup'].values
effics   = thr_df['parallel_efficiency'].values * 100

l1, = ax1.plot(threads, speedups, 'o-', color=C_PARALLEL, label='Measured speedup')
l2, = ax1.plot(threads, threads.astype(float), '--', color=C_IDEAL, alpha=0.7, label='Ideal linear')
ax1.fill_between(threads, speedups, threads.astype(float), alpha=0.1, color=C_IDEAL, label='_')

for t, s in zip(threads, speedups):
    ax1.annotate(f'{s:.2f}×', xy=(t, s), xytext=(0, 7),
                 textcoords='offset points', ha='center', fontsize=8, color=C_PARALLEL)

l3, = ax2.plot(threads, effics, '^--', color=C_SERIAL, alpha=0.85, label='Efficiency (%)')
for t, e in zip(threads, effics):
    ax2.annotate(f'{e:.0f}%', xy=(t, e), xytext=(0,-14),
                 textcoords='offset points', ha='center', fontsize=8, color=C_SERIAL)

ax1.set_title('Speedup vs Thread Count (MNIST, n_estimators=100)')
ax1.set_xlabel('Thread Count (n_jobs)')
ax1.set_ylabel('Speedup', color=C_PARALLEL)
ax2.set_ylabel('Parallel Efficiency (%)', color=C_SERIAL)
ax1.set_xticks(threads)
ax1.legend([l1,l2,l3], [l.get_label() for l in [l1,l2,l3]], loc='upper left')
plt.tight_layout()
save_fig(fig, 'fig4_speedup_vs_threads')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 — Amdahl's Law Fit
# ─────────────────────────────────────────────────────────────────────────────
def amdahl(n, fs):
    return 1.0 / (fs + (1.0 - fs) / n)

fig, ax = plt.subplots(figsize=(7, 4))
N_m = thr_df['n_jobs'].values.astype(float)
S_m = thr_df['speedup'].values.astype(float)
ax.scatter(N_m, S_m, color=C_PARALLEL, s=90, zorder=5, label='Measured')
try:
    popt, _ = curve_fit(amdahl, N_m, S_m, p0=[0.2], bounds=(1e-6, 1-1e-6))
    fs = float(popt[0]); max_sp = 1.0 / fs
    N_s = np.linspace(1, 16, 300)
    ax.plot(N_s, amdahl(N_s, fs), '-', color=C_SERIAL, label=f"Amdahl fit  (f_s = {fs:.3f})")
    ax.axhline(max_sp, color='gray', linestyle='--', linewidth=1.2,
               label=f'Theoretical max = {max_sp:.2f}×')
    ax.text(0.55, 0.22, f'$S(N)=1\\,/\\,(f_s+(1-f_s)/N)$\n$f_s={fs:.3f}$  →  max={max_sp:.2f}×',
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
except Exception:
    pass
ax.set_title("Amdahl's Law Fit (MNIST, n_estimators=100)")
ax.set_xlabel('Number of Threads (N)')
ax.set_ylabel('Speedup')
ax.set_xlim(0, 17); ax.legend(loc='lower right')
plt.tight_layout()
save_fig(fig, 'fig5_amdahls_law')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 — Time Saved per Configuration (stacked bar)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
xi = np.arange(len(summary_df)); w = 0.5

parallel_times = summary_df['parallel_time_s'].values
saved_times    = summary_df['time_saved_s'].values

ax.bar(xi, parallel_times, w, label='Parallel time', color=C_PARALLEL, edgecolor='white')
ax.bar(xi, saved_times,    w, bottom=parallel_times,
       label='Time saved by parallelisation', color=C_SAVED, edgecolor='white', alpha=0.85)

for i, (pt, st) in enumerate(zip(parallel_times, saved_times)):
    total = pt + st
    pct   = st / total * 100
    ax.text(i, total + 0.3, f'{pct:.0f}% saved', ha='center', fontsize=8, fontweight='bold')

ax.set_title('Training Time Breakdown: Parallel vs Time Saved (MNIST)')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Training Time (s)')
ax.set_xticks(xi); ax.set_xticklabels(summary_df['n_estimators'].values)
ax.legend(); plt.tight_layout()
save_fig(fig, 'fig6_time_savings_breakdown')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 7 — Per-Class F1 Score: Serial vs Parallel (grouped bar)
# ─────────────────────────────────────────────────────────────────────────────
classes    = np.arange(10)
f1_serial  = f1_score(y_test, y_pred_serial,   average=None, zero_division=0)
f1_parallel= f1_score(y_test, y_pred_parallel, average=None, zero_division=0)

fig, ax = plt.subplots(figsize=(9, 4))
w = 0.35
ax.bar(classes - w/2, f1_serial,   w, label='Serial',   color=C_SERIAL,   edgecolor='white')
ax.bar(classes + w/2, f1_parallel, w, label='Parallel', color=C_PARALLEL, edgecolor='white')

ax.set_ylim(0, 1.12)
for c in classes:
    diff = f1_parallel[c] - f1_serial[c]
    color = 'green' if diff >= 0 else 'red'
    ax.text(c, max(f1_serial[c], f1_parallel[c]) + 0.02,
            f'{diff:+.3f}', ha='center', fontsize=7, color=color)

ax.set_title(f'Per-Class F1 Score: Serial vs Parallel\n'
             f'(MNIST digits 0–9, n_estimators={par_df["n_estimators"].max()})')
ax.set_xlabel('Digit Class')
ax.set_ylabel('F1 Score')
ax.set_xticks(classes)
ax.set_xticklabels([f'Digit {c}' for c in classes], rotation=30, ha='right')
ax.legend(); plt.tight_layout()
save_fig(fig, 'fig7_per_class_f1')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 8 — Confusion Matrices: Serial vs Parallel (side by side)
# ─────────────────────────────────────────────────────────────────────────────
cm_serial   = confusion_matrix(y_test, y_pred_serial,   normalize='true')
cm_parallel = confusion_matrix(y_test, y_pred_parallel, normalize='true')

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
digit_labels = [str(d) for d in range(10)]

for ax, cm, title, color in [
    (axes[0], cm_serial,   'Serial  (n_jobs=1)',   'Blues'),
    (axes[1], cm_parallel, 'Parallel (n_jobs=−1)', 'Oranges'),
]:
    sns.heatmap(cm, annot=True, fmt='.2f', cmap=color,
                xticklabels=digit_labels, yticklabels=digit_labels,
                ax=ax, cbar_kws={'shrink': 0.8}, linewidths=0.3)
    acc = np.diag(cm).mean() * 100
    ax.set_title(f'{title}\nMean diagonal (accuracy proxy) = {acc:.1f}%', fontsize=11)
    ax.set_xlabel('Predicted Digit')
    ax.set_ylabel('True Digit')

fig.suptitle(f'Confusion Matrices: Serial vs Parallel\n'
             f'(MNIST, n_estimators={par_df["n_estimators"].max()}, normalised by true class)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
save_fig(fig, 'fig8_confusion_matrices')
plt.close()

# ─────────────────────────────────────────────────────────────────────────��───
# Manifest
# ─────────────────────────────────────────────────────────────────────────────
STEMS = [
    'fig1_training_time_vs_estimators',
    'fig2_speedup_vs_estimators',
    'fig3_accuracy_comparison',
    'fig4_speedup_vs_threads',
    'fig5_amdahls_law',
    'fig6_time_savings_breakdown',
    'fig7_per_class_f1',
    'fig8_confusion_matrices',
]

print('\n=== Figure Manifest ===')
all_ok = True
for stem in STEMS:
    for ext in ['png', 'pdf']:
        p = FIGURES / f'{stem}.{ext}'
        status = f'{p.stat().st_size/1024:.1f} KB' if p.exists() else 'MISSING'
        if not p.exists(): all_ok = False
        print(f'  {p.name}: {status}')

print('\nPhase 5 DONE.' if all_ok else '\nWARNING: some figures missing.')
