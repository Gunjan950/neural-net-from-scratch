"""
MNIST Data Loader
-----------------
Downloads MNIST from the web (if not already cached), then:
  - Normalizes pixel values to [0, 1]
  - One-hot encodes labels
  - Returns train / test splits as NumPy arrays
"""

import os
import gzip
import struct
import urllib.request
import numpy as np


# ── URLs ──────────────────────────────────────────────────────────────────────
BASE_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}

# Default cache directory (project_root/data/raw/)
DEFAULT_CACHE = os.path.join(os.path.dirname(__file__), "raw")


# ── Download helpers ───────────────────────────────────────────────────────────
def _download(filename: str, cache_dir: str) -> str:
    """Download a single MNIST file if it is not already cached."""
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, filename)
    if not os.path.exists(dest):
        url = BASE_URL + filename
        print(f"  Downloading {filename} ...", end=" ", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as response, open(dest, "wb") as out:
            out.write(response.read())
        print("done.")
    return dest


# ── IDX parsers ───────────────────────────────────────────────────────────────
def _load_images(path: str) -> np.ndarray:
    """Parse an IDX3 (images) file and return shape (N, 784) float32."""
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Bad magic number in image file: {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols).astype(np.float32)


def _load_labels(path: str) -> np.ndarray:
    """Parse an IDX1 (labels) file and return shape (N,) uint8."""
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Bad magic number in label file: {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


# ── Public API ─────────────────────────────────────────────────────────────────
def one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """
    Convert integer labels to a one-hot matrix.

    Example:
        labels = [2, 0, 1]
        returns:
        [[0,0,1,0,...],
         [1,0,0,0,...],
         [0,1,0,0,...]]
    """
    n = labels.shape[0]
    out = np.zeros((n, num_classes), dtype=np.float32)
    out[np.arange(n), labels] = 1.0
    return out


def load_mnist(cache_dir: str = DEFAULT_CACHE, normalize: bool = True):
    """
    Load (and optionally download) the MNIST dataset.

    Returns
    -------
    X_train : np.ndarray  shape (60000, 784)  float32  pixel values
    y_train : np.ndarray  shape (60000, 10)   float32  one-hot labels
    X_test  : np.ndarray  shape (10000, 784)  float32  pixel values
    y_test  : np.ndarray  shape (10000, 10)   float32  one-hot labels
    """
    print("Loading MNIST dataset...")

    # Download all four files
    paths = {key: _download(fname, cache_dir) for key, fname in FILES.items()}

    # Parse raw IDX files
    X_train = _load_images(paths["train_images"])
    y_train = _load_labels(paths["train_labels"])
    X_test  = _load_images(paths["test_images"])
    y_test  = _load_labels(paths["test_labels"])

    # Normalize pixels from [0, 255] to [0, 1]
    if normalize:
        X_train /= 255.0
        X_test  /= 255.0

    # One-hot encode labels
    y_train = one_hot(y_train)
    y_test  = one_hot(y_test)

    print(f"  Train : X={X_train.shape}  y={y_train.shape}")
    print(f"  Test  : X={X_test.shape}  y={y_test.shape}")
    print("Done.\n")

    return X_train, y_train, X_test, y_test


def get_batches(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True):
    """
    Generator that yields (X_batch, y_batch) mini-batches.

    Parameters
    ----------
    X          : shape (N, features)
    y          : shape (N, classes)  — one-hot encoded
    batch_size : number of samples per batch
    shuffle    : randomise order each call (recommended for training)
    """
    n = X.shape[0]
    indices = np.arange(n)
    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, n, batch_size):
        idx = indices[start : start + batch_size]
        yield X[idx], y[idx]


# ── Quick sanity check (run as script) ────────────────────────────────────────
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()

    print("=== Sanity Checks ===")
    print(f"Pixel range   : [{X_train.min():.3f}, {X_train.max():.3f}]  (expect 0.0 – 1.0)")
    print(f"Train labels  : {y_train.shape}  (expect (60000, 10))")
    print(f"Label row[0]  : {y_train[0]}  (one-hot vector)")
    print(f"True digit    : {y_train[0].argmax()}  (digit in first image)")

    # Batch count check
    batch_count = sum(1 for _ in get_batches(X_train, y_train, batch_size=64))
    print(f"\nBatches (size=64) : {batch_count}  (expect 938 for 60000 samples)")
