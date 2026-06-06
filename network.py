"""
Network
-------
Wires all layers together into a single object with:
  - forward()   : run input through every layer in sequence
  - backward()  : propagate loss gradient back through every layer
  - predict()   : return predicted class indices (for inference)

Architecture:
  Input (784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)
"""

import numpy as np
from nn.layers import Dense
from nn.activations import ReLU, Softmax
from nn.loss import CrossEntropyLoss


class NeuralNetwork:
    """
    3-layer fully-connected network for MNIST digit classification.

    Parameters
    ----------
    layer_sizes : list of ints describing neuron counts, e.g. [784, 128, 64, 10]
    """

    def __init__(self, layer_sizes: list = None):
        if layer_sizes is None:
            layer_sizes = [784, 128, 64, 10]

        assert len(layer_sizes) >= 2, "Need at least input + output layer."

        # Build layers automatically from layer_sizes
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            n_in  = layer_sizes[i]
            n_out = layer_sizes[i + 1]
            is_last = (i == len(layer_sizes) - 2)

            activation = Softmax() if is_last else ReLU()
            self.layers.append(Dense(n_in, n_out, activation=activation))

        self.loss_fn = CrossEntropyLoss()

    # ── Forward pass ──────────────────────────────────────────────────────────
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Push input X through every layer left-to-right.

        X      : (batch, 784)
        return : (batch, 10)  softmax probabilities
        """
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    # ── Backward pass ─────────────────────────────────────────────────────────
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        1. Compute loss
        2. Get loss gradient w.r.t. output (dL/dZ_last = y_pred - y_true)
        3. Walk layers in REVERSE, calling each layer's backward()
           Each layer:
             a) backprops through its activation
             b) computes dW, db  (stored on the layer for the optimiser)
             c) returns dX to pass to the layer below

        Returns scalar loss (float).
        """
        loss = self.loss_fn.forward(y_pred, y_true)

        # Gradient from loss: shape (batch, 10)
        grad = self.loss_fn.backward()

        # Backprop through layers in reverse order
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

        return loss

    # ── Convenience helpers ───────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class index for each sample. Shape: (batch,)"""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray):
        """
        Run full dataset through network and return (loss, accuracy).
        Processes in chunks to avoid OOM on large datasets.
        """
        chunk = 512
        losses, accs, counts = [], [], []

        for start in range(0, X.shape[0], chunk):
            Xb = X[start : start + chunk]
            yb = y_true[start : start + chunk]
            yp = self.forward(Xb)
            losses.append(self.loss_fn.forward(yp, yb) * Xb.shape[0])
            accs.append(self.loss_fn.accuracy(yp, yb) * Xb.shape[0])
            counts.append(Xb.shape[0])

        n = sum(counts)
        return sum(losses) / n, sum(accs) / n

    def __repr__(self):
        parts = []
        for i, layer in enumerate(self.layers):
            act = type(layer.activation).__name__
            parts.append(f"  [{i+1}] Dense({layer.W.shape[0]} → {layer.W.shape[1]}, {act})")
        return "NeuralNetwork(\n" + "\n".join(parts) + "\n)"
