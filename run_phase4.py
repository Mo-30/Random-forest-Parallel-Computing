"""Phase 4 — Benchmarking & Analysis (MNIST)."""
import os, sys, platform, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import joblib, sklearn, psutil

warnings.filterwarnings('ignore')

ROOT    = Path(__file__).parent
RESULTS = ROOT / 'results'

print('Loading results ...')
serial_df = pd.read_csv(RESULTS / 'serial_results.csv')
par_df    = pd.read_csv(RESULTS / 'parallel_results.csv')
thr_df    = pd.read_csv(RESULTS / 'thread_sweep_results.csv')
thr_df['speedup']             = thr_df['speedup'].fillna(1.0)
thr_df['parallel_efficiency'] = thr_df['parallel_efficiency'].fillna(1.0)

# ── Merged comparison table ─────────────────────────────────────���─────────────
merged = pd.merge(
    serial_df[['n_estimators','mean_train_time_s','std_train_time_s',
               'test_accuracy_pct','f1_macro']].rename(
        columns={'mean_train_time_s':'serial_time_s',
                 'std_train_time_s' :'serial_std_s',
                 'test_accuracy_pct':'serial_accuracy_pct',
                 'f1_macro'         :'serial_f1'}),
    par_df[['n_estimators','mean_train_time_s','std_train_time_s',
            'test_accuracy_pct','f1_macro','speedup','parallel_efficiency']].rename(
        columns={'mean_train_time_s':'parallel_time_s',
                 'std_train_time_s' :'parallel_std_s',
                 'test_accuracy_pct':'parallel_accuracy_pct',
                 'f1_macro'         :'parallel_f1'}),
    on='n_estimators'
)
merged['time_saved_s']       = merged['serial_time_s'] - merged['parallel_time_s']
merged['time_saved_pct']     = merged['time_saved_s'] / merged['serial_time_s'] * 100
merged['accuracy_delta_pct'] = (merged['serial_accuracy_pct'] - merged['parallel_accuracy_pct']).abs()

print('\n=== Comparison Table ===')
print(merged[['n_estimators','serial_time_s','parallel_time_s',
              'speedup','time_saved_pct','serial_accuracy_pct',
              'parallel_accuracy_pct','accuracy_delta_pct']].to_string(index=False))

# ── Amdahl's Law ──────────────────────────────────────────────────────────────
def amdahl(n, fs):
    return 1.0 / (fs + (1.0 - fs) / n)

N_arr = thr_df['n_jobs'].values.astype(float)
S_arr = thr_df['speedup'].values.astype(float)
try:
    popt, _ = curve_fit(amdahl, N_arr, S_arr, p0=[0.2], bounds=(1e-6, 1-1e-6))
    fs, max_sp = float(popt[0]), 1.0 / float(popt[0])
    print(f"\nAmdahl's Law: serial fraction={fs:.4f} ({fs*100:.1f}%)  "
          f"max theoretical speedup={max_sp:.2f}x")
except Exception as e:
    print(f"Amdahl fit failed: {e}"); fs, max_sp = None, None

# ── Break-even ────────────────────────────────────────────────────────────────
above = merged[merged['speedup'] > 1.0]
if not above.empty:
    print(f'Break-even: speedup > 1.0 at n_estimators={int(above.iloc[0]["n_estimators"])}')
else:
    print('Speedup never exceeds 1.0')

# ── Statistical summary ───────────────────────────────────────────────────────
print(f'\n=== Statistical Summary ===')
print(f'Mean speedup       : {merged["speedup"].mean():.2f}x')
print(f'Max speedup        : {merged["speedup"].max():.2f}x '
      f'at n_estimators={int(merged.loc[merged["speedup"].idxmax(),"n_estimators"])}')
print(f'Mean accuracy delta: {merged["accuracy_delta_pct"].mean():.3f}%')
print(f'Total time saved   : {merged["time_saved_s"].sum():.2f}s')
print(f'Max accuracy       : {merged["serial_accuracy_pct"].max():.2f}% '
      f'(serial at n_estimators={int(merged.loc[merged["serial_accuracy_pct"].idxmax(),"n_estimators"])})')

# ── Hardware ──────────────────────────────────────────────────────────────────
print(f'\nCores: {joblib.cpu_count()}  '
      f'RAM: {psutil.virtual_memory().total/1024**3:.1f}GB  '
      f'sklearn: {sklearn.__version__}  '
      f'Python: {sys.version.split()[0]}')

# ── Save ──────────────────────────────────────────────────────────────────────
merged.to_csv(RESULTS / 'summary_table.csv', index=False)
print(f'\nSaved → results/summary_table.csv')
print('Phase 4 DONE.')
