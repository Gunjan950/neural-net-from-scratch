"""
Optimizer
---------
SGD with Momentum.

Vanilla SGD:
    W = W - lr * dW

The problem: vanilla SGD oscillates and converges slowly because each
update only uses the current gradient, with no memory of past steps.

SGD + Momentum fixes this by keeping a running "velocity" vector:
    v = momentum * v - lr * dW
    W = W + v

Intuition: imagine a ball rolling downhill. Momentum lets it accelerate
in consistent directions and dampen oscillations — it rolls faster on
long gentle slopes and slows down in ravines.

Common value: momentum = 0.9  (90% of previous velocity is kept)
"""

import numpy as np


class SGD:
    """
    Stochastic Gradient Descent with Momentum.

    Parameters
    ----------
    lr       : learning rate (step size). Typical range: 0.001 – 0.1
    momentum : fraction of previous velocity to retain. 0 = vanilla SGD.
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.9):
        self.lr = lr
        self.momentum = momentum
        # Velocity buffers — one per (W, b) pair, built lazily on first step
        self._velocities = {}

    def step(self, layers: list):
        """
        Update every layer's weights and biases using stored dW / db.

        Parameters
        ----------
        layers : list of Dense layer objects (each has .W, .b, .dW, .db)
        """
        for i, layer in enumerate(layers):
            # Initialise velocity buffers on first call
            if i not in self._velocities:
                self._velocities[i] = {
                    "W": np.zeros_like(layer.W),
                    "b": np.zeros_like(layer.b),
                }

            vW = self._velocities[i]["W"]
            vb = self._velocities[i]["b"]

            # Update velocities
            vW[:] = self.momentum * vW - self.lr * layer.dW
            vb[:] = self.momentum * vb - self.lr * layer.db

            # Apply to weights
            layer.W += vW
            layer.b += vb

    def __repr__(self):
        return f"SGD(lr={self.lr}, momentum={self.momentum})"


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    import numpy as np
    from nn.network import NeuralNetwork

    np.random.seed(7)
    net = NeuralNetwork()
    opt = SGD(lr=0.01, momentum=0.9)

    # Random batch
    X      = np.random.randn(64, 784).astype(np.float32)
    y_true = np.zeros((64, 10), dtype=np.float32)
    y_true[np.arange(64), np.arange(64) % 10] = 1.0

    print("Running 20 optimiser steps on a fixed batch...\n")
    prev_loss = float("inf")
    for step in range(20):
        y_pred = net.forward(X)
        loss   = net.backward(y_pred, y_true)
        opt.step(net.layers)

        if step % 5 == 0 or step == 19:
            acc = net.loss_fn.accuracy(net.forward(X), y_true)
            print(f"  Step {step+1:>2}  loss={loss:.4f}  acc={acc:.2%}")

        # Loss should trend downward overall
        if step > 2:
            assert loss < prev_loss * 2, f"Loss exploded at step {step}!"
        prev_loss = loss

    final_loss = net.loss_fn.forward(net.forward(X), y_true)
    assert final_loss < 2.3, f"Loss didn't decrease enough: {final_loss:.4f}"
    print(f"\nFinal loss {final_loss:.4f} < 2.3026 (random baseline)  ✓")
    print("Optimiser checks passed! 🎉")
