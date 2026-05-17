"""Phase 3 — Parallel Implementation (MNIST)."""
import time, warnings, gc
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings('ignore', category=ConvergenceWarning)

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_STATE       = 42
N_TRAIN_SAMPLES    = 10000
N_ESTIMATORS_LIST  = [10, 50, 100, 200, 500]
N_RUNS             = 2
N_JOBS_FULL        = -1
MAX_DEPTH          = None
MIN_SAMPLES_SPLIT  = 2
FIXED_N_ESTIMATORS = 100

_n_cores      = joblib.cpu_count()
THREAD_COUNTS = sorted(set([1, 2, 4, _n_cores]))
THREAD_COUNTS = [t for t in THREAD_COUNTS if t <= _n_cores]

ROOT    = Path(__file__).parent
DATA    = ROOT / 'data'
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)
START = time.perf_counter()

print(f'Available cores        : {_n_cores}')
print(f'Thread counts for sweep: {THREAD_COUNTS}')

# ── Load & subsample ──────────────────────────────────────────────────────────
print('\nLoading MNIST data ...')
X_full  = np.load(DATA / 'X_train.npy')
y_full  = np.load(DATA / 'y_train.npy')
X_test  = np.load(DATA / 'X_test.npy')
y_test  = np.load(DATA / 'y_test.npy')

_, X_train, _, y_train = train_test_split(
    X_full, y_full, test_size=N_TRAIN_SAMPLES,
    stratify=y_full, random_state=RANDOM_STATE
)

serial_df    = pd.read_csv(RESULTS / 'serial_results.csv')
serial_times = dict(zip(serial_df['n_estimators'], serial_df['mean_train_time_s']))
serial_acc   = dict(zip(serial_df['n_estimators'], serial_df['test_accuracy_pct']))
print(f'Training on {X_train.shape[0]:,} samples  ({X_train.shape[1]} features)')

# ── Helpers ───────────────────────────────────────────────────────────────────
def time_fit(n_est, n_jobs, n_runs):
    times = []
    for run in range(n_runs):
        clf = RandomForestClassifier(
            n_estimators=n_est, n_jobs=n_jobs,
            max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT,
            random_state=RANDOM_STATE + run
        )
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t1 = time.perf_counter()
        times.append(t1 - t0)
        print(f'  run {run+1}/{n_runs}: {t1-t0:.4f}s')
        del clf; gc.collect()
    return float(np.mean(times)), float(np.std(times))

def evaluate(n_est, n_jobs):
    clf = RandomForestClassifier(
        n_estimators=n_est, n_jobs=n_jobs,
        max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    del clf; gc.collect()
    return {
        'test_accuracy_pct': accuracy_score(y_test, y_pred) * 100,
        'precision_macro'  : precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_macro'     : recall_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_macro'         : f1_score(y_test, y_pred, average='macro', zero_division=0),
        'y_pred'           : y_pred,
    }

# ── Experiment A: Full parallel sweep ─────────────────────────────────────────
print('\n=== Experiment A: Parallel Sweep (n_jobs=-1) ===')
par_results = []

for n_est in N_ESTIMATORS_LIST:
    ts = datetime.now().strftime('%H:%M:%S')
    print(f'\n[{ts}] n_estimators={n_est} | n_jobs={N_JOBS_FULL} | {N_RUNS} runs ...')

    mean_t, std_t = time_fit(n_est, N_JOBS_FULL, N_RUNS)
    serial_t = serial_times[n_est]
    speedup  = serial_t / mean_t

    m = evaluate(n_est, N_JOBS_FULL)
    acc_delta = abs(m['test_accuracy_pct'] - serial_acc[n_est])
    print(f'  mean={mean_t:.4f}s  speedup={speedup:.2f}x  '
          f'Accuracy={m["test_accuracy_pct"]:.2f}%  delta={acc_delta:.2f}%')

    par_results.append({
        'n_estimators': n_est, 'mean_train_time_s': mean_t,
        'std_train_time_s': std_t, 'test_accuracy_pct': m['test_accuracy_pct'],
        'precision_macro': m['precision_macro'], 'recall_macro': m['recall_macro'],
        'f1_macro': m['f1_macro'], 'n_jobs_used': _n_cores,
        'speedup': speedup,
        'parallel_efficiency': speedup / _n_cores,
        'n_train_samples': N_TRAIN_SAMPLES,
    })

# ── Save confusion matrices for best n_estimators ────────────────────────────
best_n_est = N_ESTIMATORS_LIST[-1]
print(f'\nSaving confusion matrices at n_estimators={best_n_est} ...')

# Serial confusion matrix
clf_s = RandomForestClassifier(
    n_estimators=best_n_est, n_jobs=1,
    max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT,
    random_state=RANDOM_STATE
)
clf_s.fit(X_train, y_train)
y_pred_serial = clf_s.predict(X_test)
del clf_s; gc.collect()

# Parallel confusion matrix
clf_p = RandomForestClassifier(
    n_estimators=best_n_est, n_jobs=N_JOBS_FULL,
    max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT,
    random_state=RANDOM_STATE
)
clf_p.fit(X_train, y_train)
y_pred_parallel = clf_p.predict(X_test)
del clf_p; gc.collect()

np.save(RESULTS / 'y_pred_serial.npy',   y_pred_serial)
np.save(RESULTS / 'y_pred_parallel.npy', y_pred_parallel)
np.save(RESULTS / 'y_test.npy',          y_test)
print('  Saved y_pred_serial.npy, y_pred_parallel.npy, y_test.npy')

# ── Experiment B: Thread count sweep ─────────────────────────────────────────
print(f'\n=== Experiment B: Thread Sweep (n_estimators={FIXED_N_ESTIMATORS}) ===')
thr_results = []
baseline_t  = None

for n_jobs in THREAD_COUNTS:
    ts = datetime.now().strftime('%H:%M:%S')
    print(f'\n[{ts}] n_jobs={n_jobs} | n_estimators={FIXED_N_ESTIMATORS} | {N_RUNS} runs ...')
    mean_t, std_t = time_fit(FIXED_N_ESTIMATORS, n_jobs, N_RUNS)
    if n_jobs == 1:
        baseline_t = mean_t
    speedup = baseline_t / mean_t if baseline_t else 1.0
    eff     = speedup / n_jobs
    print(f'  mean={mean_t:.4f}s  speedup={speedup:.2f}x  efficiency={eff:.2f}')
    thr_results.append({
        'n_jobs': n_jobs, 'mean_train_time_s': mean_t,
        'std_train_time_s': std_t, 'speedup': speedup,
        'parallel_efficiency': eff,
    })

# ── Save ──────────────────────────────────────────────────────────────────────
par_df = pd.DataFrame(par_results)
thr_df = pd.DataFrame(thr_results)
par_df.to_csv(RESULTS / 'parallel_results.csv', index=False)
thr_df.to_csv(RESULTS / 'thread_sweep_results.csv', index=False)

elapsed = time.perf_counter() - START
print(f'\n=== Speedup Summary ===')
print(par_df[['n_estimators','mean_train_time_s','speedup','test_accuracy_pct']].to_string(index=False))
print(f'\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f} min)')
print('Phase 3 DONE.')
