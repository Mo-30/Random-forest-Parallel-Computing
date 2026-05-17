# Random Forest Parallel Computing

![Python](https://img.shields.io/badge/Python-3.11.7-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange?logo=scikit-learn&logoColor=white)
![joblib](https://img.shields.io/badge/joblib-1.4.2-green)
![Platform](https://img.shields.io/badge/Platform-Windows%2011-lightgrey?logo=windows)
![Course](https://img.shields.io/badge/CSCI465-Parallel%20Computing-purple)

> **Empirical study of automatic Random Forest parallelization using scikit-learn's joblib backend — measuring real speedup, parallel efficiency, and Amdahl's Law on the MNIST dataset.**

---

## Overview

Modern computers have 8 or more CPU cores, yet most machine-learning programs use only one. This project measures exactly how much you gain by turning on parallelism in scikit-learn — and what the limits are.

We train a **Random Forest classifier** on the MNIST handwritten-digit dataset in both serial mode (`n_jobs=1`) and fully parallel mode (`n_jobs=-1`). The parallel version uses **joblib's loky process-pool backend**, which spawns independent worker processes that each build a subset of trees simultaneously, bypassing Python's GIL entirely.

No changes to the algorithm are needed — setting one integer parameter is enough.

**Course:** CSCI465 — Introduction to Parallel Computing  
**Institution:** Nile University, School of Information Technology and Computer Science  
**Instructor:** Dr. Islam Tharwat

---

## Authors

| Name | Email |
|------|-------|
| Mohamed Yehia | M.yehia2215@nu.edu.eg |
| Nezar Emad | N.emadeldeen2293@nu.edu.eg |
| Mohamed Sherif | M.sherif2242@nu.edu.eg |
| Karim Ayman | K.ayman2246@nu.edu.eg |
| Mostafa Adel | M.adel2265@nu.edu.eg |

---

## Results

### Serial vs. Parallel Training Time

| Trees | Serial (s) | Parallel (s) | Speedup | Accuracy |
|------:|----------:|-------------:|--------:|---------:|
| 10    | 0.426     | 0.168        | 2.53×   | 91.19%   |
| 50    | 2.113     | 0.654        | 3.23×   | 94.36%   |
| 100   | 4.570     | 1.362        | 3.35×   | 94.74%   |
| 200   | 9.540     | 2.488        | **3.84×** | 94.91% |
| 500   | 22.318    | 7.354        | 3.03×   | 95.06%   |

- Peak speedup: **3.84× at 200 trees**
- Accuracy is **identical** between serial and parallel in all configurations
- At 500 trees, parallel saves **~15 seconds per training run**

### Thread-Count Scaling (100 trees fixed)

| Cores | Time (s) | Speedup | Efficiency |
|------:|---------:|--------:|-----------:|
| 1     | 4.686    | 1.00×   | 100.0%     |
| 2     | 2.783    | 1.68×   | 84.2%      |
| 4     | 1.846    | 2.54×   | 63.4%      |
| 8     | 1.466    | 3.20×   | 40.0%      |

### Amdahl's Law

Fitting Amdahl's model `S(P) = 1 / (fs + (1-fs)/P)` to the thread-sweep data:

- **Serial fraction:** fs = 21.4% (joblib overhead + Python bookkeeping)
- **Theoretical maximum speedup:** 1 / 0.214 ≈ **4.67×** (no matter how many cores you add)

---

## Figures

### Training Time: Serial vs. Parallel
![Training Time](figures/fig1_training_time_vs_estimators.png)
*The gap between serial and parallel grows wider with more trees. Shaded bands show run-to-run variance.*

### Speedup vs. Trees (with Amdahl and Ideal references)
![Speedup vs Trees](figures/fig10_speedup_vs_ideal_vs_amdahl.png)
*Measured speedup peaks at 200 trees. The gap from the ideal line is explained by joblib startup overhead and load-imbalance at 500 trees.*

### Thread-Count Scaling
![Thread Scaling](figures/fig4_speedup_vs_threads.png)
*Speedup rises but efficiency falls as more cores are added — the 21.4% serial fraction becomes the bottleneck.*

### Amdahl's Law Decomposition
![Amdahl Decomposition](figures/fig13_amdahl_decomposition.png)
*Left: training time split into serial and parallelised portions. Right: fitted Amdahl curve vs. measured speedup — the shaded area is time lost to the serial fraction.*

---

## How It Works

### Why Random Forest parallelizes so well

A Random Forest trains `T` independent decision trees, each on its own bootstrap sample of the training data. Since no tree depends on any other, the entire training process is **embarrassingly parallel** — the work can be split across cores freely with zero communication.

```
Serial:                          Parallel (n_jobs=-1):
 Data → Core 1                    Data → Core 1 → [Trees 1..k  ]
          ↓                            → Core 2 → [Trees k+1..2k]  → Merge → Forest
       Tree 1                          → Core 3 → [Trees 2k+1.. ]
       Tree 2
       Tree 3
        ...
       Tree T
          ↓
        Forest
```

### The joblib loky backend

scikit-learn delegates all parallelism to **joblib**. By default, joblib uses the **loky** backend, which spawns worker *processes* (not threads). This is critical in Python because threads are blocked by the Global Interpreter Lock (GIL) for CPU-bound tasks. Processes get their own Python interpreter and bypass the GIL entirely.

The only user-facing change: `n_jobs=1` → `n_jobs=-1`.

---

## Project Structure

```
Random-forest-Parallel-Computing/
│
├── run_phase1.py          # Phase 1: MNIST download, preprocessing, save .npy
├── run_phase2.py          # Phase 2: Serial baseline (n_jobs=1)
├── run_phase3.py          # Phase 3: Parallel runs + thread-count sweep
├── run_phase4.py          # Phase 4: Amdahl fit, summary statistics
├── run_phase5.py          # Phase 5: 8 main visualizations
├── run_extra_viz.py       # Extra 5 parallelization-focused figures
│
├── data/                  # Preprocessed arrays (generated — not tracked in git)
│   ├── X_train.npy        #   (56,000 × 784) float32
│   ├── X_test.npy         #   (14,000 × 784) float32
│   ├── y_train.npy        #   (56,000,)
│   └── y_test.npy         #   (14,000,)
│
├── results/               # CSV output from each phase
│   ├── serial_results.csv
│   ├── parallel_results.csv
│   ├── thread_sweep_results.csv
│   └── summary_table.csv
│
├── figures/               # All generated plots (PNG + PDF, 300 DPI)
│   ├── fig1_training_time_vs_estimators.*
│   ├── fig2_speedup_vs_estimators.*
│   ├── fig3_accuracy_comparison.*
│   ├── fig4_speedup_vs_threads.*
│   ├── fig5_amdahls_law.*
│   ├── fig6_time_savings_breakdown.*
│   ├── fig7_per_class_f1.*
│   ├── fig8_confusion_matrices.*
│   ├── fig10_speedup_vs_ideal_vs_amdahl.*
│   ├── fig11_projected_scaling.*
│   ├── fig12_overhead_analysis.*
│   └── fig13_amdahl_decomposition.*
│
├── paper/
│   ├── main.tex           # IEEE-format conference paper
│   └── references.bib     # BibTeX (9 references)
│
├── docs/
│   ├── requirements.txt   # Python dependencies
│   ├── CLAUDE.md          # Project conventions
│   └── PHASE_*.md         # Per-phase specification documents
│
└── overleaf_upload.zip    # Ready-to-upload Overleaf bundle
```

---

## Setup and Installation

### Requirements

- Python 3.11+
- Anaconda or pip environment recommended

```bash
pip install -r docs/requirements.txt
```

**Core dependencies:**

| Package | Version | Purpose |
|---------|---------|---------|
| scikit-learn | ≥1.4 | Random Forest, metrics |
| joblib | ≥1.3 | Parallel backend |
| numpy | ≥1.24 | Array operations |
| pandas | ≥2.0 | Results tables |
| matplotlib | ≥3.7 | Figures |
| seaborn | ≥0.12 | Figure styling |
| tensorflow | ≥2.12 | MNIST download only |
| scipy | ≥1.10 | Amdahl's Law curve fitting |
| psutil | ≥5.9 | Hardware info |

---

## Running the Pipeline

Run each phase in order. Each script prints live progress and saves its outputs.

```bash
# Phase 1 — Download and preprocess MNIST (~1 min, runs once)
python run_phase1.py

# Phase 2 — Serial baseline benchmark
python run_phase2.py

# Phase 3 — Parallel benchmark + thread-count sweep
python run_phase3.py

# Phase 4 — Amdahl's Law analysis and statistics
python run_phase4.py

# Phase 5 — Generate all figures
python run_phase5.py
python run_extra_viz.py
```

> Total runtime is under 15 minutes on a modern 8-core machine.  
> All random seeds are fixed to 42 for full reproducibility.

### Verification after each phase

After Phase 1:
```python
import numpy as np
X = np.load('data/X_train.npy')
assert X.shape == (56000, 784) and X.max() <= 1.0
print("Phase 1 OK")
```

After Phase 3:
```python
import pandas as pd
df = pd.read_csv('results/parallel_results.csv')
print(df[['n_estimators', 'speedup', 'parallel_efficiency']])
```

---

## Paper

The full project is documented in an IEEE-format conference paper located in `paper/main.tex`.

**Sections:**
1. Introduction — motivation and contributions
2. Related Work — automatic parallelization, AI-driven tools, runtime-guided methods
3. Proposed Solution — RF embarrassing parallelism, joblib internals, diagram + algorithm
4. Evaluation and Results — all benchmarks, tables, figures, Amdahl analysis
5. Conclusion and Future Work

**To compile locally:**
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

**To compile on Overleaf:**  
Upload `overleaf_upload.zip` via **New Project → Upload Project**. Overleaf will compile automatically.

---

## Key Concepts

| Term | Definition |
|------|-----------|
| **Embarrassingly parallel** | A problem where all sub-tasks are completely independent — no communication needed |
| **n_jobs=-1** | scikit-learn parameter that uses all available CPU cores |
| **loky backend** | joblib's default process-based parallel backend — bypasses Python's GIL |
| **GIL** | Python's Global Interpreter Lock — prevents threads from running CPU code in parallel |
| **Amdahl's Law** | Formula that predicts the maximum speedup given the fraction of work that must stay serial |
| **Parallel efficiency** | Speedup ÷ number of cores — measures how well cores are being used (100% = perfect) |
| **Serial fraction (fs)** | The portion of the workload that cannot be parallelized (measured: 21.4%) |

---

## License

This project was created for academic purposes as part of CSCI465 at Nile University.
