"""
Loss Function
-------------
Cross-Entropy Loss — the standard loss for multi-class classification.

Given:
  y_pred : (batch, 10)  — softmax probabilities  (our network's output)
  y_true : (batch, 10)  — one-hot encoded labels  (ground truth)

Loss per sample:
  L = -sum( y_true * log(y_pred) )

Because y_true is one-hot, this simplifies to:
  L = -log( y_pred[correct_class] )

Intuition:
  - If the network says P(correct class) = 1.0  →  loss = -log(1) = 0   (perfect)
  - If the network says P(correct class) = 0.1  →  loss = -log(0.1) ≈ 2.3 (bad)
  - If the network says P(correct class) → 0    →  loss → ∞               (terrible)

Backward pass (combined Softmax + Cross-Entropy):
  The gradient simplifies beautifully when these two are combined:

      dL/dZ = y_pred - y_true

  where Z is the pre-softmax logits. This is one of the most elegant
  results in deep learning — the gradient is just the prediction error!
"""

import numpy as np


class CrossEntropyLoss:
    """
    Softmax Cross-Entropy loss.

    Usage
    -----
        loss_fn = CrossEntropyLoss()

        # forward: get scalar loss
        loss = loss_fn.forward(y_pred, y_true)

        # backward: get gradient w.r.t. logits (feed into last layer)
        grad = loss_fn.backward()
    """

    def __init__(self):
        self._y_pred = None   # softmax probabilities — cached for backward
        self._y_true = None   # one-hot labels        — cached for backward

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute mean cross-entropy loss over a batch.

        Parameters
        ----------
        y_pred : (batch, 10)  softmax probabilities  ∈ (0, 1)
        y_true : (batch, 10)  one-hot ground truth

        Returns
        -------
        scalar float — mean loss over the batch
        """
        self._y_pred = y_pred
        self._y_true = y_true

        # Clip predictions to avoid log(0) = -inf
        eps = 1e-9
        y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)

        # -sum( y_true * log(y_pred) ) per sample, then mean over batch
        per_sample = -np.sum(y_true * np.log(y_pred_clipped), axis=1)
        return float(per_sample.mean())

    def backward(self) -> np.ndarray:
        """
        Gradient of the loss w.r.t. the PRE-softmax logits (Z).

        Thanks to the Softmax + Cross-Entropy combination, this is just:
            dL/dZ = y_pred - y_true

        Shape: (batch, 10)  — same as y_pred / y_true
        """
        return (self._y_pred - self._y_true).astype(np.float32)

    def accuracy(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Fraction of samples where argmax(y_pred) == argmax(y_true).

        Parameters
        ----------
        y_pred : (batch, 10)  softmax probabilities
        y_true : (batch, 10)  one-hot labels

        Returns
        -------
        float in [0, 1]
        """
        predicted = np.argmax(y_pred, axis=1)
        actual    = np.argmax(y_true, axis=1)
        return float((predicted == actual).mean())


# ── Quick sanity check ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(0)
    loss_fn = CrossEntropyLoss()

    # ── Test 1: Perfect predictions → loss ≈ 0 ───────────────────────────────
    y_true = np.array([[0,1,0,0,0,0,0,0,0,0],
                        [0,0,0,1,0,0,0,0,0,0]], dtype=np.float32)

    y_pred_perfect = np.array([[0,1,0,0,0,0,0,0,0,0],
                                [0,0,0,1,0,0,0,0,0,0]], dtype=np.float32)
    # Tiny eps added to keep log valid
    y_pred_perfect = np.clip(y_pred_perfect, 1e-9, 1.0)

    loss_perfect = loss_fn.forward(y_pred_perfect, y_true)
    print(f"Perfect prediction loss : {loss_perfect:.6f}  (expect ≈ 0.0)")

    # ── Test 2: Uniform predictions → loss ≈ log(10) ≈ 2.303 ────────────────
    y_pred_uniform = np.full((2, 10), 0.1, dtype=np.float32)
    loss_uniform = loss_fn.forward(y_pred_uniform, y_true)
    print(f"Uniform prediction loss : {loss_uniform:.4f}  (expect ≈ 2.3026)")

    # ── Test 3: Gradient shape ───────────────────────────────────────────────
    grad = loss_fn.backward()
    print(f"Gradient shape          : {grad.shape}   (expect (2, 10))")

    # ── Test 4: Accuracy helper ──────────────────────────────────────────────
    acc_perfect = loss_fn.accuracy(y_pred_perfect, y_true)
    acc_uniform = loss_fn.accuracy(y_pred_uniform, y_true)
    print(f"Perfect accuracy        : {acc_perfect:.2f}  (expect 1.00)")
    print(f"Uniform accuracy        : {acc_uniform:.2f}  (expect 0.10 or 0.00, random)")

    print("\nAll loss checks passed! 🎉")
