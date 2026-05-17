# PHASE 4 — Benchmarking & Analysis
## Notebook: `04_benchmarking.ipynb`

Read CLAUDE.md before implementing this phase. Phases 1, 2, and 3 must be complete.

---

## Purpose

Load all saved results, compute the full comparative analysis, apply Amdahl's Law
to model theoretical speedup limits, and produce a clean summary table that feeds
directly into the paper's Evaluation section. No new model training happens here.

---

## What This Notebook Must Accomplish

### 1. Load All Results
Load all three CSVs from `results/`:
- `serial_results.csv`
- `parallel_results.csv`
- `thread_sweep_results.csv`
- Print all three as formatted tables immediately after loading
- Verify no NaN values in any column — print confirmation

### 2. Merged Comparison Table
Merge serial and parallel results on `n_estimators` to create a single master comparison table:
- Columns: `n_estimators`, `serial_time_s`, `parallel_time_s`, `speedup`,
  `time_saved_s`, `time_saved_pct`, `serial_accuracy_pct`, `parallel_accuracy_pct`, `accuracy_delta_pct`
- Compute `time_saved_s = serial_time_s - parallel_time_s`
- Compute `time_saved_pct = (time_saved_s / serial_time_s) × 100`
- Compute `accuracy_delta_pct = |serial_accuracy - parallel_accuracy|`
- This table is Table 1 in the paper — format it cleanly
- Save to `results/summary_table.csv`

### 3. Amdahl's Law Analysis
Apply Amdahl's Law to model the theoretical speedup limits:
- Amdahl's Law: Speedup(N) = 1 / (S + (1-S)/N), where S is serial fraction, N is core count
- Estimate S (the serial fraction) by fitting Amdahl's curve to the measured thread sweep data
  using `scipy.optimize.curve_fit` — find the S value that best matches observed speedup
- Print the fitted S value and interpret it: what fraction of RF training is inherently serial?
  (bootstrapping, feature selection setup, and result aggregation are the serial portions)
- Compute theoretical maximum speedup as N → ∞: Speedup_max = 1/S
- Print: "Based on our measurements, approximately {S×100:.1f}% of the training process
  is inherently serial, limiting maximum theoretical speedup to {1/S:.2f}×"
- This becomes a key analytical paragraph in the paper

### 4. Parallel Efficiency Analysis
Compute and analyze parallel efficiency across the thread sweep:
- Parallel efficiency = Speedup / N_threads
- Print efficiency for each thread count as a percentage
- Identify the point of diminishing returns — where does adding a core give less than 50% efficiency?
- Explain the efficiency drop in a markdown cell: inter-process communication overhead,
  memory bandwidth saturation, OS scheduling overhead at high thread counts

### 5. Scaling Analysis — Tree Count Effect
Analyze how speedup changes with the number of trees:
- For each n_estimators, compute: speedup, time saved, and efficiency
- Identify the minimum n_estimators where parallel is definitively faster than serial
  (speedup > 1.0) — this is the "parallelization break-even point"
- Print this insight prominently: "Parallelization breaks even at approximately {X} trees
  on this hardware configuration"
- Discuss why: at low tree counts, process spawning overhead dominates over compute savings

### 6. Statistical Summary
Compute summary statistics across all experiments:
- Mean speedup across all n_estimators configurations
- Max speedup achieved and at which configuration
- Mean accuracy difference between serial and parallel (should be near 0%)
- Total training time saved across all configurations combined
- Print all as a clean summary block — this is the Abstract's "key results" paragraph

### 7. Hardware Context
Document the hardware configuration in a markdown cell:
- Number of physical cores used (from Phase 3)
- Operating system and Python version
- This becomes the Evaluation Setup subsection in the paper

### 8. Save Summary
- Save `results/summary_table.csv` — the master merged table
- Print total rows and columns as confirmation

---

## Expected Outputs at Completion

- `results/summary_table.csv` — complete merged analysis table
- Amdahl's Law fitted S parameter and theoretical maximum speedup
- Break-even tree count identified and printed
- Parallel efficiency curve values printed for all thread counts
- Clean statistical summary block ready to copy into the paper abstract

---

## Quality Checks Before Moving to Phase 5

Verify all of these before proceeding:
- Speedup values make physical sense given core count (speedup should not exceed core count significantly)
- Accuracy delta between serial and parallel is less than 3% for all configurations
- Amdahl's curve fit converged without error
- summary_table.csv has exactly 5 rows with no NaN values
- Break-even point is identified and is a specific n_estimators value

---

## Key Considerations

- If speedup values are below 1.0 for small n_estimators — do not hide this, it is a
  scientifically valid and important result. The paper should discuss it as evidence of
  parallelization overhead.
- The fitted Amdahl S value may be surprisingly high (0.1–0.3 is common for scikit-learn RF)
  because joblib has non-trivial process management overhead. Document honestly.
- Scipy must be available for curve fitting — add to requirements.txt if not present
- If thread_sweep only tested up to 4 threads (4-core machine), Amdahl fitting has limited
  data points — note this as a study limitation in the paper
