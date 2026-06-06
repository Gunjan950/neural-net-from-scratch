"""
Evaluate
--------
Loads the best saved checkpoint and produces:
  1. Overall test accuracy + loss
  2. Per-class accuracy (how well does the network know each digit?)
  3. Confusion matrix plot  → saved as confusion_matrix.png
  4. Sample predictions grid (correct ✓ and wrong ✗) → saved as predictions.png
  5. Training history curves (loss + accuracy) → saved as training_history.png

Run after training:
    python evaluate.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data.loader import load_mnist
from nn.network import NeuralNetwork

CHECKPOINT = os.path.join("checkpoints", "best.npz")
HISTORY_FILE = os.path.join("checkpoints", "history.npz")
LAYER_SIZES = [784, 128, 64, 10]


# ── Weight loading ─────────────────────────────────────────────────────────────
def load_weights(net, path):
    data = np.load(path)
    for i, layer in enumerate(net.layers):
        layer.W = data[f"W{i}"]
        layer.b = data[f"b{i}"]


# ── 1. Confusion matrix ────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true_idx, y_pred_idx, save_path="confusion_matrix.png"):
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true_idx, y_pred_idx):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    im = ax.imshow(cm, cmap="Blues")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(range(10), color="white", fontsize=11)
    ax.set_yticklabels(range(10), color="white", fontsize=11)
    ax.set_xlabel("Predicted digit", color="white", fontsize=13, labelpad=10)
    ax.set_ylabel("True digit", color="white", fontsize=13, labelpad=10)
    ax.set_title("Confusion Matrix — MNIST Test Set", color="white", fontsize=15, pad=14)

    thresh = cm.max() / 2
    for i in range(10):
        for j in range(10):
            color = "white" if cm[i, j] < thresh else "#0f0f1a"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=9, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved → {save_path}")


# ── 2. Sample predictions grid ────────────────────────────────────────────────
def plot_predictions(X_test, y_true_idx, y_pred_idx, probs,
                     n=32, save_path="predictions.png"):
    """Show n sample images with their true label, predicted label, and confidence."""
    # Mix correct and wrong predictions
    correct_idx = np.where(y_true_idx == y_pred_idx)[0]
    wrong_idx   = np.where(y_true_idx != y_pred_idx)[0]
    n_wrong   = min(8, len(wrong_idx))
    n_correct = n - n_wrong
    chosen = np.concatenate([
        np.random.choice(correct_idx, n_correct, replace=False),
        np.random.choice(wrong_idx,   n_wrong,   replace=False),
    ])
    np.random.shuffle(chosen)

    cols = 8
    rows = n // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 2.1))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle("Sample Predictions  (✓ correct  |  ✗ wrong)", color="white",
                 fontsize=14, y=1.01)

    for ax, idx in zip(axes.flat, chosen):
        img  = X_test[idx].reshape(28, 28)
        true = y_true_idx[idx]
        pred = y_pred_idx[idx]
        conf = probs[idx, pred] * 100
        correct = (true == pred)

        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_facecolor("#0f0f1a")
        ax.axis("off")

        color  = "#4ade80" if correct else "#f87171"   # green / red
        symbol = "✓" if correct else "✗"
        ax.set_title(f"{symbol} {pred}  ({conf:.0f}%)\ntrue: {true}",
                     color=color, fontsize=8, pad=3)

        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved → {save_path}")


# ── 3. Training history curves ─────────────────────────────────────────────────
def plot_history(history_path, save_path="training_history.png"):
    if not os.path.exists(history_path):
        print("  No history file found — skipping history plot.")
        return

    h = np.load(history_path)
    epochs = np.arange(1, len(h["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor("#0f0f1a")

    for ax in (ax1, ax2):
        ax.set_facecolor("#0f0f1a")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")

    # Loss
    ax1.plot(epochs, h["train_loss"], color="#60a5fa", linewidth=2, label="Train")
    ax1.plot(epochs, h["val_loss"],   color="#f472b6", linewidth=2, label="Val",   linestyle="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Cross-Entropy Loss")
    ax1.legend(facecolor="#1e1e3a", labelcolor="white")
    ax1.grid(True, color="#222244", linewidth=0.5)

    # Accuracy
    ax2.plot(epochs, h["train_acc"], color="#60a5fa", linewidth=2, label="Train")
    ax2.plot(epochs, h["val_acc"],   color="#f472b6", linewidth=2, label="Val",   linestyle="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.set_ylim(0, 1)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax2.legend(facecolor="#1e1e3a", labelcolor="white")
    ax2.grid(True, color="#222244", linewidth=0.5)

    fig.suptitle("Training History", color="white", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved → {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def evaluate():
    if not os.path.exists(CHECKPOINT):
        print(f"No checkpoint found at {CHECKPOINT}. Run train.py first.")
        return

    # Load data + model
    _, _, X_test, y_test = load_mnist()
    net = NeuralNetwork(LAYER_SIZES)
    load_weights(net, CHECKPOINT)

    # Run inference
    probs      = net.forward(X_test)
    y_pred_idx = np.argmax(probs,  axis=1)
    y_true_idx = np.argmax(y_test, axis=1)

    loss, acc = net.evaluate(X_test, y_test)

    # ── Report ────────────────────────────────────────────────────────────────
    print("\n" + "═" * 45)
    print("        EVALUATION — MNIST Test Set")
    print("═" * 45)
    print(f"  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {acc:.2%}  ({int(acc*10000)}/10000 correct)")
    print()

    # Per-class accuracy
    print("  Per-digit accuracy:")
    for digit in range(10):
        mask      = (y_true_idx == digit)
        digit_acc = (y_pred_idx[mask] == digit).mean()
        bar       = "█" * int(digit_acc * 20) + "░" * (20 - int(digit_acc * 20))
        print(f"    {digit}  [{bar}]  {digit_acc:.2%}")

    print()
    print("Saving plots...")
    np.random.seed(0)
    plot_confusion_matrix(y_true_idx, y_pred_idx)
    plot_predictions(X_test, y_true_idx, y_pred_idx, probs)
    plot_history(HISTORY_FILE)
    print("\nDone! 🎉")


if __name__ == "__main__":
    evaluate()
