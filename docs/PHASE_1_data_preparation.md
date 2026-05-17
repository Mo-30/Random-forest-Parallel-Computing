# PHASE 1 — Data Preparation
## Notebook: `01_data_preparation.ipynb`

Read CLAUDE.md before implementing this phase.

---

## Purpose

Load CIFAR-10, preprocess it into a format suitable for scikit-learn's RandomForestClassifier,
perform a reproducible stratified train/test split, and save everything to disk so all subsequent
phases use the exact same data. This notebook runs once. Every other notebook loads from `data/`.

---

## What This Notebook Must Accomplish

### 1. Environment Validation
Before loading any data, validate the environment:
- Print Python version, scikit-learn version, numpy version, joblib version
- Detect and print the number of physical CPU cores available using `os.cpu_count()`
  and `joblib.cpu_count()` — both values matter and may differ
- Print total available RAM using `psutil` or by reading system info
- This section becomes the "Experimental Setup" paragraph in the paper

### 2. Data Loading
Load CIFAR-10 using `tensorflow.keras.datasets.cifar10.load_data()`.
- Do not manually download zip files — use the API
- Check if processed `.npy` files already exist in `data/` before loading — skip loading if they do
- Print the raw shapes immediately after loading to confirm correct ingestion
- Print class names mapped to their integer labels (0=airplane, 1=automobile, etc.)

### 3. Preprocessing
Transform the raw CIFAR-10 arrays into Random Forest-compatible format:
- **Flatten** each 32×32×3 image into a 1D vector of 3,072 features
- **Normalize** pixel values from [0, 255] integer range to [0.0, 1.0] float32 range
- Do NOT apply PCA or any dimensionality reduction — the high feature count is intentional,
  it creates the computational load needed to demonstrate meaningful parallelization speedup
- Do NOT apply any data augmentation — this is inference benchmarking, not model optimization
- Print shapes before and after flattening to confirm transformation is correct

### 4. Stratified Train/Test Split
Perform an 80/20 stratified split on the full 60,000-image dataset:
- Use `sklearn.model_selection.train_test_split` with `stratify=y` and `random_state=42`
- Stratification ensures class balance is preserved across both splits — critical for
  valid accuracy comparison between serial and parallel versions
- Print the resulting shapes: X_train, X_test, y_train, y_test
- Print class distribution in both train and test sets to verify stratification worked correctly
- This split is the only split used in the entire project — never re-split in later phases

### 5. Exploratory Data Analysis
Provide a clear understanding of the data for the paper's dataset description section:
- Print a summary statistics table: mean pixel value, std, min, max per split
- Print the number of samples per class in both train and test sets as a formatted table
- Display 10 sample images from the training set with their class labels
  (one per class, in a 2×5 grid) using matplotlib — save this as `figures/dataset_sample.png`
  but do NOT include it as a paper figure (it is for understanding only)
- Print total feature dimensionality and explain what it means computationally

### 6. Save to Disk
Save the four arrays to `data/` using `numpy.save`:
- `data/X_train.npy` — shape (48000, 3072), float32
- `data/X_test.npy`  — shape (12000, 3072), float32
- `data/y_train.npy` — shape (48000,), int32
- `data/y_test.npy`  — shape (12000,), int32
- After saving, reload each file and verify shapes match originals — print confirmation
- Print file sizes in MB for each saved array

---

## Expected Outputs at Completion

- Four `.npy` files written to `data/` directory
- Console output showing all shapes, class distributions, and system info
- One sample grid image saved to `figures/dataset_sample.png`
- Zero errors or warnings related to data loading or shape mismatches

---

## Quality Checks Before Moving to Phase 2

Verify all of these are true before proceeding:
- `X_train.shape == (48000, 3072)`
- `X_test.shape == (12000, 3072)`
- `X_train.max() <= 1.0` and `X_train.min() >= 0.0`
- Class counts are approximately equal across all 10 classes in both splits
- All four `.npy` files exist on disk and can be reloaded without error

---

## Key Considerations

- The 48,000 training samples × 3,072 features matrix is large — confirm memory is sufficient
  before proceeding (roughly 560 MB for float32). If RAM is a concern, use float16 instead.
- CIFAR-10 is a 10-class problem — y values are integers 0–9, not one-hot encoded
- `load_data()` returns y as shape (N, 1) — squeeze to (N,) before splitting
- The random_state=42 used here must be documented and used consistently everywhere
