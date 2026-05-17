"""Phase 2 — Serial Baseline (MNIST)."""
import time, warnings, gc
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings('ignore', category=ConvergenceWarning)

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_STATE      = 42
N_TRAIN_SAMPLES   = 10000
N_ESTIMATORS_LIST = [10, 50, 100, 200, 500]
N_RUNS            = 2
N_JOBS            = 1
MAX_DEPTH         = None
MIN_SAMPLES_SPLIT = 2

ROOT    = Path(__file__).parent
DATA    = ROOT / 'data'
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)
START = time.perf_counter()

# ── Load & subsample ──────────────────────────────────────────────────────────
print('Loading MNIST data ...')
X_full  = np.load(DATA / 'X_train.npy')
y_full  = np.load(DATA / 'y_train.npy')
X_test  = np.load(DATA / 'X_test.npy')
y_test  = np.load(DATA / 'y_test.npy')

_, X_train, _, y_train = train_test_split(
    X_full, y_full, test_size=N_TRAIN_SAMPLES,
    stratify=y_full, random_state=RANDOM_STATE
)
print(f'Training on {X_train.shape[0]:,} samples  ({X_train.shape[1]} features)')
print(f'Test set   : {X_test.shape[0]:,} samples')
print(f'Config     : n_estimators={N_ESTIMATORS_LIST}  N_RUNS={N_RUNS}  N_JOBS={N_JOBS}')

# ── Experiment ────────────────────────────────────────────────────────────────
results = []

for n_est in N_ESTIMATORS_LIST:
    ts = datetime.now().strftime('%H:%M:%S')
    print(f'\n[{ts}] n_estimators={n_est} | n_jobs={N_JOBS} | {N_RUNS} timing runs ...')

    times = []
    for run in range(N_RUNS):
        clf = RandomForestClassifier(
            n_estimators=n_est, n_jobs=N_JOBS,
            max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT,
            random_state=RANDOM_STATE + run
        )
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t1 = time.perf_counter()
        times.append(t1 - t0)
        print(f'  run {run+1}/{N_RUNS}: {t1-t0:.4f}s')
        del clf; gc.collect()

    mean_t, std_t = float(np.mean(times)), float(np.std(times))
    print(f'  mean={mean_t:.4f}s  std={std_t:.4f}s')

    clf = RandomForestClassifier(
        n_estimators=n_est, n_jobs=N_JOBS,
        max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    del clf; gc.collect()

    acc  = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='macro', zero_division=0)
    print(f'  Accuracy={acc:.2f}%  F1={f1:.4f}  Prec={prec:.4f}  Rec={rec:.4f}')

    results.append({
        'n_estimators': n_est, 'mean_train_time_s': mean_t,
        'std_train_time_s': std_t, 'test_accuracy_pct': acc,
        'precision_macro': prec, 'recall_macro': rec,
        'f1_macro': f1, 'n_jobs': N_JOBS,
        'n_train_samples': N_TRAIN_SAMPLES,
    })

# ── Save ──────────────────────────────────────────────────────────────────────
df = pd.DataFrame(results)
df.to_csv(RESULTS / 'serial_results.csv', index=False)
elapsed = time.perf_counter() - START
print(f'\n=== Serial Results ===')
print(df[['n_estimators','mean_train_time_s','test_accuracy_pct','n_jobs']].to_string(index=False))
print(f'\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f} min)')
print('Phase 2 DONE.')
