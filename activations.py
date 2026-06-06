"""
Activations
-----------
ReLU  : used in hidden layers  — adds non-linearity
Softmax : used in output layer — converts logits to probabilities

Each activation stores its input during forward() so backward()
can compute the correct gradient.
"""

import numpy as np


class ReLU:
    """
    Rectified Linear Unit:  f(x) = max(0, x)

    Forward : zero out every negative value
    Backward: gradient passes through where x > 0, blocked where x <= 0
    """

    def __init__(self):
        self._input = None          # cached for backward pass

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        return np.maximum(0.0, x)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        # Derivative of ReLU: 1 where input > 0, else 0
        return grad_out * (self._input > 0).astype(np.float32)

    def __call__(self, x):
        return self.forward(x)


class Softmax:
    """
    Softmax:  p_i = exp(x_i) / sum(exp(x_j))

    Converts a vector of raw scores (logits) into a probability
    distribution (all values positive, sum to 1).

    Numerical stability trick: subtract max(x) before exp() to
    prevent overflow — the result is mathematically identical.

    Note: In practice the backward pass for Softmax is combined with
    the Cross-Entropy loss (see loss.py), so backward() here is a
    no-op placeholder kept for API consistency.
    """

    def __init__(self):
        self._output = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Shift by row-max for numerical stability
        shifted = x - x.max(axis=1, keepdims=True)
        exp_x   = np.exp(shifted)
        out     = exp_x / exp_x.sum(axis=1, keepdims=True)
        self._output = out
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        # Combined with cross-entropy; grad_out is already dL/dlogits
        return grad_out

    def __call__(self, x):
        return self.forward(x)
