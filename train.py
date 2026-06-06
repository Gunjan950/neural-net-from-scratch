"""
Training Loop
-------------
Entry point for training the neural network on MNIST.

Run:
    python train.py

What happens:
  1. Load & preprocess MNIST (download if needed)
  2. Build network: 784 → 128 → 64 → 10
  3. For each epoch:
       a. Shuffle training data
       b. Split into mini-batches of 64
       c. Forward pass  → compute loss
       d. Backward pass → compute gradients
       e. Optimiser step → update weights
       f. Log train loss/acc + val loss/acc
  4. Save best weights to checkpoints/best.npz
"""

import os
import time
import numpy as np

from data.loader import load_mnist, get_batches
from nn.network import NeuralNetwork
from nn.optimizer import SGD

# ── Hyperparameters ────────────────────────────────────────────────────────────
LAYER_SIZES = [784, 128, 64, 10]
LEARNING_RATE = 0.01
MOMENTUM      = 0.9
EPOCHS        = 20
BATCH_SIZE    = 64
CHECKPOINT_DIR = "checkpoints"

# ── Helpers ────────────────────────────────────────────────────────────────────
def save_weights(net: NeuralNetwork, path: str):
    """Save all layer weights and biases to a .npz file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {}
    for i, layer in enumerate(net.layers):
        arrays[f"W{i}"] = layer.W
        arrays[f"b{i}"] = layer.b
    np.savez(path, **arrays)


def load_weights(net: NeuralNetwork, path: str):
    """Restore weights from a .npz file into the network."""
    data = np.load(path)
    for i, layer in enumerate(net.layers):
        layer.W = data[f"W{i}"]
        layer.b = data[f"b{i}"]


def format_bar(current, total, width=20):
    """Simple ASCII progress bar."""
    filled = int(width * current / total)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {current}/{total}"


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    # 1. Data
    X_train, y_train, X_test, y_test = load_mnist()

    # Use 10 000 samples from training set as a validation split
    X_val, y_val     = X_train[-10000:], y_train[-10000:]
    X_train, y_train = X_train[:-10000], y_train[:-10000]
    print(f"Train: {X_train.shape[0]} samples  |  Val: {X_val.shape[0]}  |  Test: {X_test.shape[0]}\n")

    # 2. Network + optimiser
    np.random.seed(42)
    net = NeuralNetwork(LAYER_SIZES)
    opt = SGD(lr=LEARNING_RATE, momentum=MOMENTUM)

    print(net)
    print(f"\nOptimiser : {opt}")
    print(f"Epochs    : {EPOCHS}   Batch size: {BATCH_SIZE}\n")
    print("─" * 70)
    print(f"{'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>8}  {'Time':>6}")
    print("─" * 70)

    # 3. Training loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_path = os.path.join(CHECKPOINT_DIR, "best.npz")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        batch_losses, batch_accs = [], []

        for X_batch, y_batch in get_batches(X_train, y_train, BATCH_SIZE):
            # Forward
            y_pred = net.forward(X_batch)
            # Backward (returns loss)
            loss = net.backward(y_pred, y_batch)
            # Optimiser step
            opt.step(net.layers)

            batch_losses.append(loss)
            batch_accs.append(net.loss_fn.accuracy(y_pred, y_batch))

        # Epoch metrics
        train_loss = float(np.mean(batch_losses))
        train_acc  = float(np.mean(batch_accs))
        val_loss, val_acc = net.evaluate(X_val, y_val)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_weights(net, best_path)
            flag = " ← best"
        else:
            flag = ""

        print(f"{epoch:>5}  {train_loss:>10.4f}  {train_acc:>8.2%}  "
              f"{val_loss:>8.4f}  {val_acc:>8.2%}  {elapsed:>5.1f}s{flag}")

    print("─" * 70)

    # 4. Final test evaluation using best weights
    print(f"\nLoading best checkpoint (val_acc={best_val_acc:.2%}) ...")
    load_weights(net, best_path)
    test_loss, test_acc = net.evaluate(X_test, y_test)
    print(f"Test Loss : {test_loss:.4f}")
    print(f"Test Acc  : {test_acc:.2%}  🎉")

    # Save history for evaluate.py
    np.savez(os.path.join(CHECKPOINT_DIR, "history.npz"), **{k: np.array(v) for k, v in history.items()})
    print(f"\nWeights  → {best_path}")
    print(f"History  → {CHECKPOINT_DIR}/history.npz")
    return net, history


if __name__ == "__main__":
    train()
