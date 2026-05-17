# PHASE 3 — Parallel Implementation
## Notebook: `03_parallel_implementation.ipynb`

Read CLAUDE.md before implementing this phase. Phases 1 and 2 must be complete.

---

## Purpose

Implement the automatically parallelized Random Forest using joblib via scikit-learn's
`n_jobs` parameter. Run two experiments: (1) a full tree-count sweep matching Phase 2
exactly using all available cores, and (2) a thread-count sweep at fixed tree count
to study scaling behavior. Prove correctness by verifying accuracy matches serial exactly.

---

## What This Notebook Must Accomplish

### 1. Load Data and Serial Baseline
- Load the four arrays from `data/` — same as Phase 2
- Load `results/serial_results.csv` — this is the baseline every result is compared against
- Print available CPU core count: `joblib.cpu_count()` and `os.cpu_count()`
- Print the joblib version and default backend — document which backend is used (loky)

### 2. Configuration
Define all experiment parameters in a single configuration cell:
- `RANDOM_STATE = 42` — identical to Phase 2
- `N_ESTIMATORS_LIST = [10, 50, 100, 200, 500]` — identical to Phase 2
- `THREAD_COUNTS = [1, 2, 4, 8]` — for the thread sweep (adjust max to actual core count)
- `N_RUNS = 3` — identical to Phase 2
- `FIXED_N_ESTIMATORS = 200` — used for the thread-count sweep experiment
- `N_JOBS_FULL = -1` — use all cores for the main sweep

### 3. Experiment A — Full Parallel Sweep (Matching Phase 2)
For each value in N_ESTIMATORS_LIST, with n_jobs=-1:
- Follow the exact same timing protocol as Phase 2 — N_RUNS repetitions,
  same random_state increments, same perf_counter timing of only the `.fit()` call
- After timing: train one evaluation model, predict on X_test, record all metrics
- **Correctness check:** compare test accuracy against the serial result for the same
  n_estimators. Print whether they match within a 2% tolerance. Note that small differences
  are acceptable due to different random states across runs — the key check is that
  both versions produce reasonable and comparable accuracy, not bit-identical results
- Compute speedup = serial_mean_time / parallel_mean_time for each configuration
- Print speedup immediately after each configuration with a formatted message

### 4. Experiment B — Thread Count Sweep
Fix n_estimators = FIXED_N_ESTIMATORS and sweep across THREAD_COUNTS:
- For each thread count, use `n_jobs=thread_count` explicitly
- Follow the same N_RUNS timing protocol
- Compute speedup relative to the n_jobs=1 result from this same experiment
  (not from Phase 2 — this gives a clean apples-to-apples thread scaling measurement)
- Compute parallel efficiency = speedup / thread_count — this reveals how well
  additional cores are utilized (perfect scaling = 1.0, real systems always < 1.0)
- Print speedup and efficiency for each thread count as a formatted table

### 5. Joblib Backend Analysis
Include a markdown cell explaining joblib's parallelism mechanism:
- Explain that scikit-learn uses joblib's `Parallel` and `delayed` internally
- Explain the loky backend: process-based parallelism (not threads) to bypass Python's GIL
- Explain why process-based parallelism is used for CPU-bound tasks like tree building
- Explain that each worker process receives a copy of the data — discuss the memory overhead
- This analysis becomes a subsection in the paper's Proposed Solution section

### 6. Results Assembly — Parallel Sweep
Assemble a DataFrame for Experiment A matching the structure of serial_results.csv:
- Same columns as serial_results.csv plus: `speedup`, `parallel_efficiency`, `n_jobs_used`
- Display as formatted table

### 7. Results Assembly — Thread Sweep
Assemble a separate DataFrame for Experiment B:
- Columns: `n_jobs`, `mean_train_time_s`, `std_train_time_s`, `speedup`, `parallel_efficiency`
- Display as formatted table

### 8. Save Results
- Save Experiment A to `results/parallel_results.csv`
- Save Experiment B to `results/thread_sweep_results.csv`
- Print confirmation for both saves

---

## Expected Outputs at Completion

- `results/parallel_results.csv` — 5 rows, one per n_estimators
- `results/thread_sweep_results.csv` — one row per thread count tested
- Console output showing speedup for every configuration
- Correctness verification printed for each n_estimators value
- Zero use of `time.time()` — only `time.perf_counter()`

---

## Quality Checks Before Moving to Phase 4

Verify all of these before proceeding:
- Speedup values are greater than 1.0 for n_jobs=-1 (parallelism is actually faster)
- Accuracy values are within 3% of serial counterparts across all n_estimators
- Thread sweep shows increasing speedup with more threads (not necessarily linear)
- Parallel efficiency decreases as thread count increases (expected behavior — document it)
- Both CSV files exist with correct column structure

---

## Key Considerations

- `n_jobs=-1` means use all logical cores. On a hyperthreaded CPU this may include virtual cores.
  Document whether your machine uses physical or logical cores — this affects efficiency interpretation.
- The loky backend spawns separate processes — this has overhead for small n_estimators (10, 50).
  Speedup at low tree counts may be less than 1.0 (parallel is SLOWER). This is expected,
  scientifically valid, and should be prominently discussed. It demonstrates that parallelization
  has overhead that only pays off above a certain workload threshold — a key paper insight.
- Do not set `prefer='threads'` in joblib — threads cannot parallelize CPU-bound Python code
  due to the GIL. The default process-based backend is correct.
- Memory usage with n_jobs=-1 multiplies approximately by the number of workers —
  monitor RAM carefully during 500-tree experiments
- The FIXED_N_ESTIMATORS for the thread sweep should be large enough that parallel overhead
  is amortized — 200 is a good default, but adjust if timing is too fast on your machine
