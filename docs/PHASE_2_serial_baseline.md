# PHASE 2 — Serial Baseline Implementation
## Notebook: `02_serial_baseline.ipynb`

Read CLAUDE.md before implementing this phase. Phase 1 must be complete.

---

## Purpose

Establish a rigorous serial performance baseline by training RandomForestClassifier with
`n_jobs=1` across multiple tree count configurations. This is the ground truth — every
speedup ratio in the paper is computed relative to these timing numbers.

---

## What This Notebook Must Accomplish

### 1. Load Data
Load the four arrays saved by Phase 1 from `data/`:
- Immediately print shapes and dtypes of all four arrays to confirm correct loading
- Confirm normalization by printing X_train min/max values
- Do not re-split, re-normalize, or modify data in any way

### 2. Configuration
Define all experiment parameters in a single configuration cell at the top:
- `RANDOM_STATE = 42` — must match Phase 1 exactly
- `N_ESTIMATORS_LIST = [10, 50, 100, 200, 500]` — the sweep values for tree count
- `N_RUNS = 3` — number of timing repetitions per configuration
- `MAX_DEPTH = None` — unlimited depth, standard RF setting
- `N_JOBS = 1` — serial, fixed for this entire notebook
- `MIN_SAMPLES_SPLIT = 2` — scikit-learn default

### 3. Serial Training Experiment
For each value in N_ESTIMATORS_LIST, perform the following:
- Print a clear header announcing which configuration is starting and when
- Train the RandomForestClassifier exactly N_RUNS times, each with identical parameters
  but incrementing the random_state by run index to get slightly different trees
  (random_state = RANDOM_STATE + run_index) — this prevents identical tree construction
  while keeping results reproducible
- Record wall-clock training time for each run using `time.perf_counter()` — measure only
  the `.fit()` call, nothing else
- After all runs for a configuration: compute mean training time and standard deviation
- Train one final model with RANDOM_STATE for evaluation — predict on X_test
- Compute and record: test accuracy, precision (macro), recall (macro), F1 (macro)
- Print all metrics immediately after each configuration completes
- Append results to a running list — do not store models in memory

### 4. Results Assembly
After all configurations complete, assemble a clean results DataFrame with columns:
- `n_estimators` — tree count
- `mean_train_time_s` — mean training time in seconds across N_RUNS
- `std_train_time_s` — standard deviation of training time
- `test_accuracy_pct` — accuracy as percentage
- `precision_macro` — macro-averaged precision
- `recall_macro` — macro-averaged recall
- `f1_macro` — macro-averaged F1 score
- `n_jobs` — always 1 in this notebook (for downstream merging clarity)

Display the DataFrame as a formatted table. Print a summary: which n_estimators gave
best accuracy, what the accuracy range was, what the time range was.

### 5. Baseline Profiling Analysis
Provide a brief computational analysis in markdown cells:
- Estimate theoretical time complexity of serial RF training: O(n_estimators × n_samples × n_features × log n_samples)
- Compute and print the time scaling ratio between consecutive n_estimators values
  (e.g., time at 100 trees / time at 50 trees — should be approximately 2.0)
- This confirms training time scales linearly with tree count, as expected
- This analysis appears in the paper's Proposed Solution section

### 6. Save Results
Save the results DataFrame to `results/serial_results.csv` with all columns.
- Print confirmation with file path and row count
- Also save a human-readable version: print the full table with proper formatting
- Print the total wall-clock time this notebook took to run from start to finish

---

## Expected Outputs at Completion

- `results/serial_results.csv` with 5 rows (one per n_estimators value)
- Console output showing all timing and accuracy results per configuration
- Clear printed summary of baseline performance ranges
- Zero `n_jobs` values other than 1 anywhere in this notebook

---

## Quality Checks Before Moving to Phase 3

Verify all of these before proceeding:
- All 5 n_estimators configurations completed without error
- Accuracy values are reasonable for CIFAR-10 with RF (expect 35–50% range — RF on raw pixels is not state-of-the-art, that is expected and should be noted)
- Time scaling between n_estimators roughly linear (ratio close to 2.0 between doubling steps)
- `results/serial_results.csv` exists and has exactly 5 rows and all expected columns
- No `n_jobs` parameter other than 1 was used anywhere

---

## Key Considerations

- RF on raw CIFAR-10 pixels without feature extraction will NOT achieve high accuracy —
  expect 35–50%. This is completely acceptable. The paper is about parallelization speed,
  not classification accuracy. State this explicitly in a markdown cell.
- Training 500 trees on 48,000 samples × 3,072 features serially may take 5–15 minutes
  depending on the machine. This is expected and is precisely what motivates parallelization.
- Do not use `warm_start=True` — it changes tree construction behavior and invalidates
  the independence assumption central to the paper's argument
- The standard deviation of timing across 3 runs should be small (< 10% of mean) —
  if it is large, note it in a markdown cell and consider running 5 times instead
- Memory: a 500-tree RF on this dataset can use 2–4 GB RAM — monitor during training
