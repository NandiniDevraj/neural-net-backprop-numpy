"""
Two-Layer Neural Network — Backpropagation from Scratch
========================================================
A minimal NumPy implementation of a feedforward neural network trained
with backpropagation and SGD with momentum. No deep learning frameworks.

Concepts demonstrated:
  - Forward pass: ReLU hidden layer + softmax output
  - Backward pass: chain rule, gradient computation for W1, b1, W2, b2
  - SGD with momentum (velocity accumulation)
  - Cross-entropy loss
  - Hyperparameter sensitivity: hidden units, learning rate, momentum
  - Comparison to scikit-learn's MLPClassifier as a sanity check

Why MSE loss is worse than cross-entropy for classification
-----------------------------------------------------------
With MSE + sigmoid output, the gradient contains a σ(z)(1 − σ(z)) term
that vanishes when the network is confident (saturated neuron). Cross-
entropy + softmax cancels this term algebraically, giving a cleaner
gradient of just (ŷ − y) and faster, more stable training.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TwoLayerMLP:
    """
    Fully connected network: input → ReLU hidden layer → softmax output.

    Parameters
    ----------
    input_dim : int
    hidden_units : int
        Number of neurons in the single hidden layer.
    output_dim : int
        Number of classes.
    lr : float
        Learning rate.
    momentum : float
        Momentum coefficient for SGD (0 = vanilla GD, 0.9 = typical).
    epochs : int
    """

    def __init__(
        self,
        input_dim: int,
        hidden_units: int = 10,
        output_dim: int = 3,
        lr: float = 0.01,
        momentum: float = 0.0,
        epochs: int = 200,
    ):
        self.lr = lr
        self.momentum = momentum
        self.epochs = epochs

        # Xavier-ish small random init
        self.W1 = 0.01 * np.random.randn(input_dim, hidden_units)
        self.b1 = np.zeros(hidden_units)
        self.W2 = 0.01 * np.random.randn(hidden_units, output_dim)
        self.b2 = np.zeros(output_dim)

        # Momentum velocity buffers
        self.vW1 = self.vb1 = 0
        self.vW2 = self.vb2 = 0

    # --- Activations ---

    @staticmethod
    def _relu(x):
        return np.maximum(0, x)

    @staticmethod
    def _relu_grad(x):
        return (x > 0).astype(float)

    @staticmethod
    def _softmax(x):
        # subtract row max for numerical stability
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    # --- Training ---

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TwoLayerMLP":
        K = self.W2.shape[1]
        y_onehot = np.eye(K)[y]
        n = X.shape[0]

        for _ in range(self.epochs):
            # ---- Forward pass ----
            z1 = X @ self.W1 + self.b1        # (n, H)
            a1 = self._relu(z1)               # (n, H)
            z2 = a1 @ self.W2 + self.b2       # (n, K)
            a2 = self._softmax(z2)            # (n, K) — predicted probs

            # ---- Backward pass (cross-entropy loss) ----
            # Output layer delta: dL/dz2 = ŷ - y  (cross-entropy + softmax cancel)
            dz2 = (a2 - y_onehot) / n         # (n, K)
            dW2 = a1.T @ dz2                  # (H, K)
            db2 = dz2.sum(axis=0)             # (K,)

            # Hidden layer delta
            da1 = dz2 @ self.W2.T             # (n, H)
            dz1 = da1 * self._relu_grad(z1)   # (n, H)
            dW1 = X.T @ dz1                   # (D, H)
            db1 = dz1.sum(axis=0)             # (H,)

            # ---- SGD with momentum ----
            self.vW2 = self.momentum * self.vW2 + self.lr * dW2
            self.vb2 = self.momentum * self.vb2 + self.lr * db2
            self.vW1 = self.momentum * self.vW1 + self.lr * dW1
            self.vb1 = self.momentum * self.vb1 + self.lr * db1

            self.W2 -= self.vW2
            self.b2 -= self.vb2
            self.W1 -= self.vW1
            self.b1 -= self.vb1

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        a1 = self._relu(X @ self.W1 + self.b1)
        a2 = self._softmax(a1 @ self.W2 + self.b2)
        return np.argmax(a2, axis=1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def cross_validate_mlp(model_fn, X, y, n_splits=5, scale=True):
    """
    Stratified k-fold CV for the custom MLP with full metric reporting.
    Scaling happens inside the fold to prevent data leakage.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    accs, precisions, recalls, f1s = [], [], [], []
    all_true, all_pred = [], []

    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if scale:
            sc = StandardScaler().fit(X_tr)
            X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)

        model = model_fn()
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)

        all_true.extend(y_te)
        all_pred.extend(y_pred)

        pr, re, f1, _ = precision_recall_fscore_support(
            y_te, y_pred, average="weighted", zero_division=0
        )
        accs.append(accuracy_score(y_te, y_pred))
        precisions.append(pr)
        recalls.append(re)
        f1s.append(f1)

    print(f"  Accuracy : {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print(f"  Precision: {np.mean(precisions):.3f} ± {np.std(precisions):.3f}")
    print(f"  Recall   : {np.mean(recalls):.3f} ± {np.std(recalls):.3f}")
    print(f"  F1       : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
    print(f"  Confusion matrix:\n{confusion_matrix(all_true, all_pred)}")
    return float(np.mean(accs))


def sklearn_mlp_baseline(X, y, hidden_units=10, lr=0.01, momentum=0.9, n_splits=5):
    """scikit-learn MLPClassifier as reference."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    accs = []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
        clf = MLPClassifier(
            hidden_layer_sizes=(hidden_units,),
            learning_rate_init=lr,
            momentum=momentum,
            max_iter=500,
            random_state=0,
        )
        clf.fit(X_tr, y_tr)
        accs.append(accuracy_score(y_te, clf.predict(X_te)))
    print(f"  sklearn MLP: {np.mean(accs):.3f} ± {np.std(accs):.3f}")


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def run_experiments():
    iris = load_iris()
    X, y = iris.data, iris.target
    n_in = X.shape[1]   # 4 features

    print("\n=== Baseline: 10 hidden units, lr=0.01, momentum=0.9 ===")
    cross_validate_mlp(
        lambda: TwoLayerMLP(input_dim=n_in, hidden_units=10, lr=0.01, momentum=0.9, epochs=300),
        X, y
    )

    print("\n=== Hyperparameter study: hidden units ===")
    for hu in [5, 10, 20]:
        print(f"\n  hidden_units={hu}")
        cross_validate_mlp(
            lambda hu=hu: TwoLayerMLP(input_dim=n_in, hidden_units=hu, lr=0.01, momentum=0.9, epochs=300),
            X, y
        )

    print("\n=== Hyperparameter study: learning rate ===")
    for lr in [0.001, 0.01, 0.05]:
        print(f"\n  lr={lr}")
        cross_validate_mlp(
            lambda lr=lr: TwoLayerMLP(input_dim=n_in, hidden_units=10, lr=lr, momentum=0.9, epochs=300),
            X, y
        )

    print("\n=== Hyperparameter study: momentum ===")
    for mom in [0.0, 0.5, 0.9, 0.99]:
        print(f"\n  momentum={mom}")
        cross_validate_mlp(
            lambda mom=mom: TwoLayerMLP(input_dim=n_in, hidden_units=10, lr=0.05, momentum=mom, epochs=300),
            X, y
        )

    print("\n=== scikit-learn baseline ===")
    sklearn_mlp_baseline(X, y, hidden_units=10, lr=0.01, momentum=0.9)


if __name__ == "__main__":
    run_experiments()
