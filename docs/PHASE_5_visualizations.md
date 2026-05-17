# PHASE 5 — Visualizations
## Notebook: `05_visualizations.ipynb`

Read CLAUDE.md before implementing this phase. All previous phases must be complete.

---

## Purpose

Produce all paper-ready figures from the saved results. Every figure must be publication
quality: clean, readable at small sizes, properly labeled, and saved at 300 DPI as both
PNG and PDF. No model training. No new computation. Only visualization.

---

## Global Style Configuration

Define a global matplotlib/seaborn style at the top of the notebook applied to all figures:
- Style: `seaborn-v0_8-whitegrid` — clean academic look
- Font family: serif (matches IEEE paper font style)
- Font sizes: title 14pt, axis labels 12pt, tick labels 10pt, legend 10pt
- Figure DPI: 300 for saving, standard for display
- Color palette: define a consistent 2-color palette used throughout —
  one color for serial (e.g. muted blue `#4878CF`), one for parallel (e.g. muted orange `#E87722`)
  These same two colors must appear in every figure that compares serial vs parallel.
- Line width: 2.0 for all plot lines
- Marker size: 8 for all data points
- Grid: subtle, alpha=0.4
- All figures saved to `figures/` as both `.png` (300 DPI) and `.pdf`

---

## Figure 1 — Training Time vs Number of Trees
**Filename:** `fig1_training_time_vs_estimators.png/.pdf`
**Type:** Line chart with markers

### What to Show
Both serial and parallel training time on the same axes, across all n_estimators values.
X-axis: Number of Trees (10, 50, 100, 200, 500) — use log scale if the range warrants it.
Y-axis: Mean Training Time (seconds) — linear scale.
Two lines: "Serial (n_jobs=1)" and "Parallel (n_jobs=-1, all cores)".
Error bands: shaded region showing ±1 standard deviation around each line.

### Annotations
- Annotate the exact time values at n_estimators=500 for both lines
- Add a text annotation showing the speedup at the highest n_estimators point
- Include a horizontal gap annotation between the two lines at n_estimators=500
  showing "Xm Xs saved"

### What This Figure Proves
That parallel training is faster and that the gap grows with more trees — more work = better parallelism payoff.

---

## Figure 2 — Speedup vs Number of Trees
**Filename:** `fig2_speedup_vs_estimators.png/.pdf`
**Type:** Bar chart with error indicators

### What to Show
Speedup ratio on Y-axis for each n_estimators value on X-axis.
Single color bars (use the parallel color from the palette).
A dashed horizontal reference line at y=1.0 labeled "No speedup (baseline)".
Error bars showing speedup uncertainty propagated from timing std values.

### Annotations
- Label each bar with its exact speedup value (e.g., "3.2×") centered above the bar
- Color bars below 1.0 differently (use a muted red) — this is the overhead-dominated regime
- Add a subtitle below the x-axis: "Measured on [N]-core machine"

### What This Figure Proves
The relationship between workload size and parallelization benefit — shows break-even point visually.

---

## Figure 3 — Accuracy Comparison Serial vs Parallel
**Filename:** `fig3_accuracy_comparison.png/.pdf`
**Type:** Grouped bar chart

### What to Show
For each n_estimators: two bars side by side — serial accuracy and parallel accuracy.
Both bars use the established 2-color palette.
Y-axis: Test Accuracy (%) starting from a minimum that makes differences visible
(do not start at 0 — zoom to the range of actual values ± 2%).

### Annotations
- Label each bar group with n_estimators value
- Add a text box in the corner stating: "Mean accuracy difference: X.XX%"
- Add a note: "Identical train/test split used for all experiments"

### What This Figure Proves
That parallelization does not sacrifice accuracy — correctness is maintained.
The near-identical bar heights are the central correctness argument.

---

## Figure 4 — Speedup vs Thread Count (Scaling Behavior)
**Filename:** `fig4_speedup_vs_threads.png/.pdf`
**Type:** Line chart with dual Y-axis

### What to Show
Primary Y-axis (left): Measured speedup vs thread count — line with markers.
Secondary Y-axis (right): Parallel efficiency (%) vs thread count — dashed line with markers.
X-axis: Number of threads/workers (1, 2, 4, 8 or whatever was tested).
An ideal linear speedup reference line: y = x (labeled "Ideal linear speedup").

### Annotations
- Label each measured speedup point with its exact value
- Label each efficiency point with its percentage
- Shade the region between measured and ideal speedup lines in a light color
  to visually show the "efficiency gap"
- Add axis labels that are unambiguous: "Speedup (×)" and "Parallel Efficiency (%)"

### What This Figure Proves
How well additional cores are utilized — demonstrates diminishing returns and
gives empirical evidence for the Amdahl's Law analysis.

---

## Figure 5 — Amdahl's Law Fit
**Filename:** `fig5_amdahls_law.png/.pdf`
**Type:** Line chart — measured vs theoretical

### What to Show
X-axis: Number of threads (1 through 16, even if not all were measured — extrapolate the curve).
Y-axis: Speedup.
Three elements:
1. Measured speedup points — scatter markers
2. Fitted Amdahl's Law curve — smooth line through the full x-range
3. Theoretical maximum speedup — horizontal dashed line labeled "Max speedup = 1/S = X.X×"

### Annotations
- Add equation text on the figure: "Amdahl's Law: S(N) = 1 / (f + (1−f)/N)"
- Label the fitted serial fraction: "Fitted serial fraction f = X.XX"
- Mark on the x-axis where the curve flattens to within 10% of maximum

### What This Figure Proves
The fundamental limit of parallelization for this workload — grounded in theory.
This is the most analytically rigorous figure and should appear prominently in the paper.

---

## Bonus Figure (Optional) — Per-Class Accuracy Heatmap
**Filename:** `fig6_per_class_accuracy.png/.pdf`
**Type:** Heatmap / grouped bar chart

### What to Show
For serial and parallel at n_estimators=200: per-class precision or recall for all 10 CIFAR-10 classes.
This shows which classes are harder (truck vs airplane etc.) and confirms both versions behave identically.

### When to Include
Only if time permits and all 5 main figures are clean and complete.

---

## Final Notebook Cell — Figure Manifest
The last cell must print a complete manifest:
- List every figure file saved, with its path and file size
- Confirm both PNG and PDF versions exist for each
- Print the total number of figures generated

---

## Quality Checks for Every Figure

Before saving each figure, verify:
- Title is present and descriptive
- Both axes have labels with units where applicable
- Legend is present when multiple series are shown
- Font sizes are readable at half the original size (figures shrink in IEEE columns)
- No overlapping text anywhere
- Color is meaningful not decorative — serial always one color, parallel always the other
- Grid lines are subtle, not distracting
- No figure has a colored background — white only

---

## Key Considerations

- IEEE two-column format means figures are approximately 3.5 inches wide when printed.
  Design figures to be readable at that size. Prefer simple, uncluttered layouts.
- PDF format is preferred for submission — vector graphics scale without pixelation
- If seaborn-v0_8-whitegrid is unavailable, use seaborn-whitegrid as fallback
- Never use default matplotlib colors — always use the defined palette for consistency
- Figures are the most scrutinized part of a parallel computing paper — invest time here
