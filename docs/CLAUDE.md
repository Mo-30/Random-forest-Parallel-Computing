# CLAUDE.md — Parallel Random Forest Project

## Read This First

This file is the single source of truth for this project. Read it entirely before touching any file.
Each implementation phase has its own guidance file in `phases/`. Follow them in order.
Do not skip phases. Do not combine phases into one notebook.

---

## Project Overview

This is an undergraduate research project for CSCI465/ECEN433 (Introduction to Parallel Computing),
submitted in IEEE conference format. The project demonstrates **automatic parallelization** applied
to machine learning — specifically, parallelizing Random Forest training using joblib.

The core academic contribution is:
- Implementing a serial Random Forest baseline (n_jobs=1)
- Applying automatic parallelization via joblib (n_jobs=-1 and explicit thread counts)
- Benchmarking both on identical data splits across varying configurations
- Proving that parallelization is correct (identical accuracy) and efficient (measurable speedup)

The word "automatic" is key — joblib handles thread/process management without manual intervention.
This maps directly to the course's automatic parallelization theme.

---

## Use Case Description

### Problem
Random Forest training is inherently sequential in its naive form — each decision tree is built
one at a time. On a dataset of 60,000 images with 3,072 features each, training 500 trees
sequentially can take several minutes. Modern laptops have 4–16 cores sitting idle during this.

### Solution
Each decision tree in a Random Forest is **fully independent** of every other tree — no tree
needs the result of another to be built. This is a textbook case of embarrassingly parallel
computation. Joblib's `Parallel` and `delayed` primitives, used internally by scikit-learn's
`n_jobs` parameter, automatically distribute tree construction across all available CPU cores.

### Dataset
**CIFAR-10** — 60,000 color images (32×32×3 pixels) across 10 classes (airplane, car, bird, etc.)
- 50,000 training images, 10,000 test images (standard split used as source)
- Images are flattened to 3,072-feature vectors for Random Forest input
- Pixel values normalized to [0, 1] range
- Loaded via `tensorflow.keras.datasets.cifar10` or `torchvision` — prefer keras for simplicity
- The same stratified 80/20 train/test split is used for ALL experiments, fixed by random_state

### Why This Dataset
CIFAR-10 is a standard computer vision benchmark. Using it means:
- Results are reproducible and comparable to published literature
- The high feature count (3,072) creates genuine computational load that stresses parallelism
- 10 balanced classes allow stratified splitting and meaningful accuracy comparison
- It is small enough to run locally on a laptop but large enough to show real speedup differences

---

## File Structure

```
Parallel_Computing_Project/
│
├                         
│
├── docs/                           ← Implementation guidance files (read before each notebook)
|   |── CLAUDE.md  ← You are here. Read first, always.
│   ├── PHASE_1_data_preparation.md
│   ├── PHASE_2_serial_baseline.md
│   ├── PHASE_3_parallel_implementation.md
│   ├── PHASE_4_benchmarking.md
│   └── PHASE_5_visualizations.md
│
├── notebooks/                        ← All implementation lives here as Jupyter notebooks
│   ├── 01_data_preparation.ipynb
│   ├── 02_serial_baseline.ipynb
│   ├── 03_parallel_implementation.ipynb
│   ├── 04_benchmarking.ipynb
│   └── 05_visualizations.ipynb
│
├── data/                             ← Raw and processed data
│   ├── X_train.npy
│   ├── X_test.npy
│   ├── y_train.npy
│   └── y_test.npy
│
├── results/                          ← All experiment outputs as CSV
│   ├── serial_results.csv
│   ├── parallel_results.csv
│   ├── thread_sweep_results.csv
│   └── summary_table.csv
│
├── figures/                          ← Paper-ready figures (PNG 300 DPI + PDF)
│   ├── fig1_training_time_vs_estimators.png
│   ├── fig2_speedup_vs_estimators.png
│   ├── fig3_accuracy_comparison.png
│   ├── fig4_speedup_vs_threads.png
│   └── fig5_amdahls_law.png
│
└── requirements.txt                  ← All dependencies pinned
```

---

## Notebook Conventions — Apply to Every Notebook

### Structure of Every Notebook
Every notebook must follow this exact cell order pattern:
1. **Title markdown cell** — notebook title, phase number, one-sentence purpose
2. **Imports cell** — all imports grouped and commented by category
3. **Configuration cell** — all tunable parameters defined as constants at the top (RANDOM_STATE, N_ESTIMATORS_LIST, etc.). No magic numbers anywhere else.
4. **Section markdown cells** — clearly separate each logical section with a markdown header
5. **Code cells** — one logical operation per cell, never monolithic
6. **Output/result cells** — every meaningful result printed or displayed immediately after computation
7. **Save cell** — always the last code cell, saves all outputs to disk

### Code Quality Rules
- Every function must have a docstring explaining parameters and return values
- No inline magic numbers — all constants defined in the configuration cell
- All random operations seeded with RANDOM_STATE = 42
- Use `time.perf_counter()` for all timing — never `time.time()`
- Every result DataFrame must be printed as a formatted table before saving
- Suppress only nuisance warnings (ConvergenceWarning) — never suppress all warnings blindly

### Output Quality Rules
- Every timing result printed with 4 decimal places in seconds
- Every accuracy printed as a percentage with 2 decimal places
- Every speedup printed with 2 decimal places followed by "×"
- DataFrames displayed with `display()` not `print()` for proper Jupyter rendering
- Progress must be visible — use descriptive `print()` statements before long operations

### What NOT to Do
- Do not hardcode file paths — use `pathlib.Path` with relative paths from project root
- Do not re-download data if `data/` files already exist — always check first
- Do not run experiments more than 3 times each — average the 3 runs
- Do not mix serial and parallel experiments in the same notebook
- Do not generate figures in any notebook except `05_visualizations.ipynb`
- Do not modify `data/` files after Phase 1 completes

---

## Dependencies (requirements.txt content)

```
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
tensorflow>=2.13.0
jupyter>=1.0.0
ipykernel>=6.0.0
tqdm>=4.65.0
```

---

## Execution Order

Run notebooks strictly in this order:
1. `01_data_preparation.ipynb` — must complete and save to `data/` before anything else
2. `02_serial_baseline.ipynb` — must complete and save to `results/` before Phase 3
3. `03_parallel_implementation.ipynb` — must complete and save to `results/` before Phase 4
4. `04_benchmarking.ipynb` — reads from both serial and parallel results
5. `05_visualizations.ipynb` — reads from all results, produces all figures

---

## Academic Integrity Notes

- All results must be reproducible — fixed random seeds everywhere
- Timing results must be averaged over exactly 3 runs — document this in the paper
- Accuracy must be reported on the same test set for serial and parallel
- Do not cherry-pick best timing results — report the average
