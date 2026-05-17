"""Extra visualizations focused on serial vs parallel analysis."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.optimize import curve_fit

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
    'xtick.labelsize': 9,   'ytick.labelsize': 9,  'legend.fontsize': 9,
    'lines.linewidth': 2.0, 'lines.markersize': 7,  'grid.alpha': 0.4,
})

C_SERIAL   = '#4878CF'
C_PARALLEL = '#E87722'
C_IDEAL    = '#4daf4a'
C_AMDAHL   = '#9467bd'
C_OVERHEAD = '#d62728'
DPI = 300

# ── Load ──────────────────────────────────────────────────────────────────────
serial_df  = pd.read_csv(RESULTS / 'serial_results.csv')
par_df     = pd.read_csv(RESULTS / 'parallel_results.csv')
thr_df     = pd.read_csv(RESULTS / 'thread_sweep_results.csv')
summary_df = pd.read_csv(RESULTS / 'summary_table.csv')
thr_df['speedup']             = thr_df['speedup'].fillna(1.0)
thr_df['parallel_efficiency'] = thr_df['parallel_efficiency'].fillna(1.0)

n_cores   = int(par_df['n_jobs_used'].iloc[0])
estimators = serial_df['n_estimators'].values

def save_fig(fig, stem):
    for ext in ['png', 'pdf']:
        fig.savefig(FIGURES / f'{stem}.{ext}', dpi=DPI, bbox_inches='tight')
    print(f'  [OK] {stem}.png + .pdf')

print('Generating extra visualizations ...\n')

# ─────────────────────────────────────────────────────────────────────────────
# Fig 9 — Time Per Tree: Serial vs Parallel
# Shows how per-tree cost decreases with more trees for parallel (overhead amortization)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))

time_per_tree_serial   = serial_df['mean_train_time_s'].values / estimators
time_per_tree_parallel = par_df['mean_train_time_s'].values    / estimators

ax.plot(estimators, time_per_tree_serial   * 1000, 'o-', color=C_SERIAL,
        label='Serial (n_jobs=1)')
ax.plot(estimators, time_per_tree_parallel * 1000, 's-', color=C_PARALLEL,
        label='Parallel (n_jobs=−1)')

# Annotate each point
for x, ys, yp in zip(estimators, time_per_tree_serial*1000, time_per_tree_parallel*1000):
    ax.annotate(f'{ys:.1f}', xy=(x, ys), xytext=(0, 7),
                textcoords='offset points', ha='center', fontsize=7, color=C_SERIAL)
    ax.annotate(f'{yp:.1f}', xy=(x, yp), xytext=(0,-13),
                textcoords='offset points', ha='center', fontsize=7, color=C_PARALLEL)

# Shade the overhead gap at small tree counts
ax.fill_between(estimators, time_per_tree_parallel*1000, time_per_tree_serial*1000,
                alpha=0.08, color=C_IDEAL, label='Per-tree savings')

ax.set_title('Average Time per Tree: Serial vs Parallel\n'
             '(Lower = more efficient; gap shows amortized parallelisation gain)')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Time per Tree (milliseconds)')
ax.set_xticks(estimators)
ax.legend(loc='upper right')
plt.tight_layout()
save_fig(fig, 'fig9_time_per_tree')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 10 — Measured Speedup vs Ideal vs Amdahl Maximum
# The definitive parallel computing comparison chart
# ─────────────────────────────────────────────────────────────────────────────
def amdahl(n, fs):
    return 1.0 / (fs + (1.0 - fs) / n)

# Fit Amdahl from thread sweep
N_arr = thr_df['n_jobs'].values.astype(float)
S_arr = thr_df['speedup'].values.astype(float)
try:
    popt, _ = curve_fit(amdahl, N_arr, S_arr, p0=[0.2], bounds=(1e-6, 1-1e-6))
    fs_fitted = float(popt[0])
    amdahl_max = 1.0 / fs_fitted
except Exception:
    fs_fitted  = 0.25
    amdahl_max = 4.0

fig, ax = plt.subplots(figsize=(7, 4))
xi = np.arange(len(estimators))
w  = 0.25

# Three bar groups: measured, ideal (n_cores), Amdahl max
measured_speedup = summary_df['speedup'].values
ideal_speedup    = np.full(len(estimators), float(n_cores))
amdahl_speedup   = np.full(len(estimators), amdahl_max)

b1 = ax.bar(xi - w,   measured_speedup, w, label='Measured speedup',
            color=C_PARALLEL, edgecolor='white')
b2 = ax.bar(xi,       amdahl_speedup,   w, label=f"Amdahl max ({amdahl_max:.1f}×, f_s={fs_fitted:.2f})",
            color=C_AMDAHL,   edgecolor='white', alpha=0.8)
b3 = ax.bar(xi + w,   ideal_speedup,    w, label=f'Ideal linear ({n_cores}×)',
            color=C_IDEAL,    edgecolor='white', alpha=0.7)

# Value labels on measured bars
for bar, s in zip(b1, measured_speedup):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f'{s:.2f}×', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_title('Measured Speedup vs Amdahl Maximum vs Ideal Linear\n'
             f'(MNIST, {n_cores}-core machine)')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Speedup')
ax.set_xticks(xi)
ax.set_xticklabels(estimators)
ax.legend(loc='upper right')
plt.tight_layout()
save_fig(fig, 'fig10_speedup_vs_ideal_vs_amdahl')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 11 — Projected Scaling to Larger Workloads
# Extrapolates serial and parallel times to show compounding savings
# ─────────────────────────────────────────────────────────────────────────────

# Fit linear scaling from observed data (time ≈ slope × n_estimators)
serial_slope   = np.polyfit(estimators, serial_df['mean_train_time_s'].values, 1)[0]
parallel_slope = np.polyfit(estimators, par_df['mean_train_time_s'].values,    1)[0]

extended_estimators = np.array([10, 50, 100, 200, 500, 1000, 2000, 5000])
serial_projected    = serial_slope   * extended_estimators
parallel_projected  = parallel_slope * extended_estimators

fig, ax = plt.subplots(figsize=(8, 4))

# Actual (solid) vs projected (dashed)
cutoff = len(estimators)
ax.plot(extended_estimators[:cutoff], serial_projected[:cutoff],
        'o-', color=C_SERIAL,   label='Serial — measured')
ax.plot(extended_estimators[cutoff-1:], serial_projected[cutoff-1:],
        'o--', color=C_SERIAL,  alpha=0.5, label='Serial — projected')

ax.plot(extended_estimators[:cutoff], parallel_projected[:cutoff],
        's-', color=C_PARALLEL, label='Parallel — measured')
ax.plot(extended_estimators[cutoff-1:], parallel_projected[cutoff-1:],
        's--', color=C_PARALLEL, alpha=0.5, label='Parallel — projected')

# Shade the time-saved region
ax.fill_between(extended_estimators,
                parallel_projected, serial_projected,
                alpha=0.1, color=C_IDEAL, label='Time saved region')

# Annotate time saved at 5000 trees
saved_5000 = serial_projected[-1] - parallel_projected[-1]
ax.annotate(f'{saved_5000/60:.1f} min\nsaved at\n5000 trees',
            xy=(5000, (serial_projected[-1] + parallel_projected[-1]) / 2),
            xytext=(-120, 0), textcoords='offset points',
            fontsize=9, ha='center',
            arrowprops=dict(arrowstyle='->', color='gray'),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))

ax.axvline(x=500, color='gray', linestyle=':', linewidth=1.2, alpha=0.7)
ax.text(520, ax.get_ylim()[1] * 0.05 if ax.get_ylim()[1] > 0 else 1,
        '← measured\n    projected →', fontsize=8, color='gray')

ax.set_title('Projected Training Time: Serial vs Parallel\n'
             '(Solid = measured, dashed = linear extrapolation)')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Training Time (s)')
ax.set_xticks(extended_estimators)
ax.set_xticklabels(extended_estimators, rotation=30)
ax.legend(loc='upper left', fontsize=8)
plt.tight_layout()
save_fig(fig, 'fig11_projected_scaling')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 12 — Overhead Analysis: Where Parallelisation Pays Off
# Shows speedup with overhead region highlighted at low tree counts
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Left: absolute times with overhead annotation
ax = axes[0]
ax.plot(estimators, serial_df['mean_train_time_s'],   'o-', color=C_SERIAL,   label='Serial')
ax.plot(estimators, par_df['mean_train_time_s'],       's-', color=C_PARALLEL, label='Parallel')

# Find break-even
break_even = summary_df[summary_df['speedup'] > 1.0]['n_estimators'].iloc[0] \
             if not summary_df[summary_df['speedup'] > 1.0].empty else None

if break_even:
    ax.axvline(x=break_even, color=C_OVERHEAD, linestyle='--', linewidth=1.5,
               label=f'Break-even ({break_even} trees)')
    ax.fill_betweenx([0, serial_df['mean_train_time_s'].max()],
                     0, break_even, alpha=0.05, color=C_OVERHEAD)
    ax.text(break_even / 2, serial_df['mean_train_time_s'].max() * 0.6,
            'Overhead\ndominates', ha='center', fontsize=8,
            color=C_OVERHEAD, style='italic')

ax.set_title('Training Time with Break-Even Point')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Training Time (s)')
ax.set_xticks(estimators); ax.legend()

# Right: speedup with overhead and ideal regions shaded
ax = axes[1]
speedups = summary_df['speedup'].values
ax.plot(estimators, speedups, 'o-', color=C_PARALLEL, linewidth=2.5, label='Measured speedup')
ax.axhline(1.0,       color=C_OVERHEAD, linestyle='--', linewidth=1.2, label='Break-even (1.0×)')
ax.axhline(n_cores,   color=C_IDEAL,    linestyle=':',  linewidth=1.2, label=f'Ideal ({n_cores}×)')
ax.axhline(amdahl_max,color=C_AMDAHL,   linestyle='-.',  linewidth=1.2, label=f"Amdahl max ({amdahl_max:.1f}×)")

# Shade overhead region (speedup < 1)
ax.fill_between(estimators, speedups, 1.0,
                where=(speedups < 1.0), alpha=0.2, color=C_OVERHEAD, label='Overhead zone')
# Shade efficiency gap
ax.fill_between(estimators, speedups, amdahl_max,
                alpha=0.07, color=C_AMDAHL, label='Efficiency gap')

for x, s in zip(estimators, speedups):
    ax.annotate(f'{s:.2f}×', xy=(x, s), xytext=(0, 8),
                textcoords='offset points', ha='center', fontsize=8, color=C_PARALLEL)

ax.set_title('Speedup Analysis with Overhead and Efficiency Zones')
ax.set_xlabel('Number of Trees (n_estimators)')
ax.set_ylabel('Speedup')
ax.set_xticks(estimators); ax.legend(fontsize=8)

plt.suptitle('Parallelisation Overhead Analysis (MNIST)', fontsize=13, fontweight='bold')
plt.tight_layout()
save_fig(fig, 'fig12_overhead_analysis')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Fig 13 — Amdahl Decomposition: Serial vs Parallelisable Work
# Visual breakdown of workload fractions for each thread count
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Left: stacked bar showing serial fraction vs parallel fraction at each thread count
ax = axes[0]
threads  = thr_df['n_jobs'].values
baseline = thr_df[thr_df['n_jobs'] == 1]['mean_train_time_s'].values[0]
total_times = thr_df['mean_train_time_s'].values

serial_part   = np.full(len(total_times), baseline * fs_fitted)  # fixed serial overhead (array)
parallel_part = total_times - serial_part                         # remaining (parallelised)
parallel_part = np.maximum(parallel_part, 0)

xi = np.arange(len(threads))
w  = 0.5
ax.bar(xi, serial_part,   w, label=f'Serial fraction  (f_s={fs_fitted:.2f})',
       color=C_OVERHEAD, edgecolor='white', alpha=0.9)
ax.bar(xi, parallel_part, w, bottom=serial_part,
       label='Parallelised fraction', color=C_PARALLEL, edgecolor='white', alpha=0.9)

for i, (sp, pp, t) in enumerate(zip(serial_part, parallel_part, threads)):
    total = sp + pp
    ax.text(i, total + 0.02, f'{total:.2f}s', ha='center', fontsize=8)

ax.set_title("Amdahl Decomposition\n(Serial overhead vs parallelised work per thread count)")
ax.set_xlabel('Thread Count (n_jobs)')
ax.set_ylabel('Training Time (s)')
ax.set_xticks(xi); ax.set_xticklabels(threads); ax.legend()

# Right: smooth Amdahl curve with measured points and annotations
ax = axes[1]
N_smooth  = np.linspace(1, 16, 300)
S_smooth  = amdahl(N_smooth, fs_fitted)
S_ideal   = N_smooth
S_measured= thr_df['speedup'].values

ax.plot(N_smooth, S_ideal,  '--', color=C_IDEAL,    alpha=0.6, label='Ideal linear speedup')
ax.plot(N_smooth, S_smooth, '-',  color=C_AMDAHL,   linewidth=2, label=f"Amdahl's Law (f_s={fs_fitted:.3f})")
ax.scatter(threads, S_measured, color=C_PARALLEL, s=80, zorder=5, label='Measured')

# Shade area between ideal and Amdahl (unavoidable loss)
ax.fill_between(N_smooth, S_smooth, S_ideal, alpha=0.1, color=C_OVERHEAD,
                label='Unavoidable serial overhead loss')

# Annotate max speedup
ax.axhline(amdahl_max, color='gray', linestyle=':', linewidth=1.2)
ax.text(12, amdahl_max + 0.1, f'Max = {amdahl_max:.2f}×', fontsize=8, color='gray')

for t, s in zip(threads, S_measured):
    ax.annotate(f'{s:.2f}×', xy=(t, s), xytext=(4, 4),
                textcoords='offset points', fontsize=8, color=C_PARALLEL)

ax.set_title("Amdahl's Law: Measured vs Theoretical\n(Shaded = performance lost to serial fraction)")
ax.set_xlabel('Number of Threads (N)')
ax.set_ylabel('Speedup')
ax.set_xlim(0.5, 12); ax.legend(fontsize=8)

plt.suptitle("Amdahl's Law Decomposition Analysis (MNIST)", fontsize=13, fontweight='bold')
plt.tight_layout()
save_fig(fig, 'fig13_amdahl_decomposition')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Manifest
# ─────────────────────────────────────────────────────────────────────────────
NEW_FIGS = ['fig9_time_per_tree', 'fig10_speedup_vs_ideal_vs_amdahl',
            'fig11_projected_scaling', 'fig12_overhead_analysis',
            'fig13_amdahl_decomposition']

print('\n=== Extra Figure Manifest ===')
all_ok = True
for stem in NEW_FIGS:
    for ext in ['png','pdf']:
        p = FIGURES / f'{stem}.{ext}'
        status = f'{p.stat().st_size/1024:.1f} KB' if p.exists() else 'MISSING'
        if not p.exists(): all_ok = False
        print(f'  {p.name}: {status}')

print('\nAll extra figures DONE.' if all_ok else '\nWARNING: some figures missing.')
