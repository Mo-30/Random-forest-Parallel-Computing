"""Phase 1 — Data Preparation (MNIST)."""
import os, sys, warnings
from pathlib import Path

import numpy as np
import joblib
import psutil
import sklearn
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20
IMG_SIZE     = 28
N_FEATURES   = IMG_SIZE * IMG_SIZE   # 784
N_CLASSES    = 10
CLASS_NAMES  = [str(d) for d in range(10)]

ROOT    = Path(__file__).parent
DATA    = ROOT / 'data'
FIGURES = ROOT / 'figures'
DATA.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# ── Environment ───────────────────────────────────────────────────────────────
print('=== Environment ===')
print(f'Python       : {sys.version.split()[0]}')
print(f'scikit-learn : {sklearn.__version__}')
print(f'NumPy        : {np.__version__}')
print(f'joblib       : {joblib.__version__}')
print(f'CPU cores    : {os.cpu_count()} logical  /  {joblib.cpu_count()} usable')
print(f'RAM          : {psutil.virtual_memory().total/1024**3:.1f} GB total  '
      f'{psutil.virtual_memory().available/1024**3:.1f} GB free')

# ── Load ──────────────────────────────────────────────────────────────────────
npy_files = [DATA/'X_train.npy', DATA/'X_test.npy',
             DATA/'y_train.npy', DATA/'y_test.npy']

if all(p.exists() for p in npy_files):
    print('\nMNIST .npy files already exist — loading from disk.')
    X_train = np.load(DATA/'X_train.npy')
    X_test  = np.load(DATA/'X_test.npy')
    y_train = np.load(DATA/'y_train.npy')
    y_test  = np.load(DATA/'y_test.npy')
    already_saved = True
else:
    print('\nLoading MNIST via TensorFlow Keras ...')
    import tensorflow as tf
    (X_raw_tr, y_raw_tr), (X_raw_te, y_raw_te) = tf.keras.datasets.mnist.load_data()
    print(f'Raw train: {X_raw_tr.shape}  Raw test: {X_raw_te.shape}')

    # Merge full 70k then re-split 80/20
    X_full = np.concatenate([X_raw_tr, X_raw_te], axis=0)
    y_full = np.concatenate([y_raw_tr, y_raw_te], axis=0).astype(np.int32)

    # Flatten 28×28 → 784, normalise [0,255]→[0,1]
    X_flat = X_full.reshape(X_full.shape[0], -1).astype(np.float32) / 255.0
    print(f'After flatten: {X_flat.shape}  range [{X_flat.min():.2f}, {X_flat.max():.2f}]')

    X_train, X_test, y_train, y_test = train_test_split(
        X_flat, y_full, test_size=TEST_SIZE, stratify=y_full, random_state=RANDOM_STATE
    )
    already_saved = False

print(f'\nX_train: {X_train.shape}  X_test: {X_test.shape}')
print(f'y_train: {y_train.shape}  y_test: {y_test.shape}')

# ── Class distribution ────────────────────────────────────────────────────────
import pandas as pd
train_counts = pd.Series(y_train).value_counts().sort_index()
test_counts  = pd.Series(y_test).value_counts().sort_index()
dist = pd.DataFrame({'digit': range(10),
                     'train': train_counts.values,
                     'test' : test_counts.values})
print('\nClass distribution:')
print(dist.to_string(index=False))

# ── Sample grid ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for digit, ax in enumerate(axes.flat):
    idx = np.where(y_train == digit)[0][0]
    ax.imshow(X_train[idx].reshape(28, 28), cmap='gray')
    ax.set_title(f'Digit {digit}', fontsize=9)
    ax.axis('off')
fig.suptitle('MNIST: one sample per class', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES/'dataset_sample.png', dpi=150, bbox_inches='tight')
plt.close()
print('\nSaved figures/dataset_sample.png')

# ── Save ──────────────────────────────────────────────────────────────────────
if not already_saved:
    for name, arr in [('X_train',X_train),('X_test',X_test),
                      ('y_train',y_train),('y_test',y_test)]:
        path = DATA / f'{name}.npy'
        np.save(path, arr)
        print(f'Saved {path.name}: {arr.shape}  {arr.dtype}  '
              f'{path.stat().st_size/1024**2:.1f} MB')

# ── Verify ────────────────────────────────────────────────────────────────────
X_tr = np.load(DATA/'X_train.npy')
X_te = np.load(DATA/'X_test.npy')
assert X_tr.shape == (56000, 784), f'Bad shape: {X_tr.shape}'
assert X_te.shape == (14000, 784), f'Bad shape: {X_te.shape}'
assert X_tr.max() <= 1.0 and X_tr.min() >= 0.0
print('\nAll quality checks PASSED.')
print('Phase 1 DONE.')
