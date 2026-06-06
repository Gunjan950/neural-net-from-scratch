"""
Layers
------
Dense (fully connected) layer:

    output = input @ W + b

  where
    input  : (batch_size, n_in)
    W      : (n_in, n_out)   — learned weights
    b      : (1, n_out)      — learned biases
    output : (batch_size, n_out)

Weight initialisation uses He initialisation (good default for ReLU).
"""

import numpy as np


class Dense:
    """
    Fully-connected layer with optional activation.

    Parameters
    ----------
    n_in     : number of input features
    n_out    : number of output neurons
    activation : an activation object with .forward() and .backward()
                 (e.g. ReLU, Softmax) — or None for a linear layer
    """

    def __init__(self, n_in: int, n_out: int, activation=None):
        self.activation = activation

        # ── He initialisation ────────────────────────────────────────────────
        # Scale weights by sqrt(2 / n_in). This keeps variance stable as
        # signals pass through ReLU layers, preventing vanishing/exploding.
        self.W = np.random.randn(n_in, n_out).astype(np.float32) * np.sqrt(2.0 / n_in)
        self.b = np.zeros((1, n_out), dtype=np.float32)

        # Gradients (filled during backward pass)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        # Cache for backprop
        self._input = None          # shape: (batch, n_in)
        self._pre_activation = None # shape: (batch, n_out)  — Z before activation

    # ── Forward pass ─────────────────────────────────────────────────────────
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x : (batch_size, n_in)
        returns: (batch_size, n_out)
        """
        self._input = x
        z = x @ self.W + self.b     # linear combination
        self._pre_activation = z

        if self.activation is not None:
            return self.activation.forward(z)
        return z

    # ── Backward pass ────────────────────────────────────────────────────────
    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """
        Receives gradient of loss w.r.t. this layer's OUTPUT.
        Returns gradient of loss w.r.t. this layer's INPUT (for the layer below).

        Also stores dW and db for the optimiser to use.

        Chain rule:
            dL/dZ  = grad_out * activation'(Z)
            dL/dW  = input.T @ dL/dZ
            dL/db  = sum(dL/dZ, axis=0)
            dL/dX  = dL/dZ @ W.T   ← passed to previous layer
        """
        # 1. Backprop through activation (if any)
        if self.activation is not None:
            grad_out = self.activation.backward(grad_out)

        batch_size = self._input.shape[0]

        # 2. Gradients w.r.t. weights and biases
        self.dW = self._input.T @ grad_out / batch_size
        self.db = grad_out.sum(axis=0, keepdims=True) / batch_size

        # 3. Gradient to pass to the previous layer
        return grad_out @ self.W.T

    def __call__(self, x):
        return self.forward(x)
