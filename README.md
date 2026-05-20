# Neural Network Backpropagation — NumPy Only

A two-layer feedforward neural network implemented entirely in NumPy to understand backpropagation and gradient-based optimization without any deep learning framework.

## Architecture

```
Input (D) → [W1, b1] → ReLU → [W2, b2] → Softmax → Output (K classes)
```

## What's implemented

| Component | Details |
|---|---|
| Forward pass | ReLU hidden layer, softmax output |
| Backward pass | Full chain-rule derivation for W1, b1, W2, b2 |
| Optimizer | SGD with momentum (velocity buffers) |
| Loss | Cross-entropy (numerically stable) |
| Evaluation | Stratified k-fold, accuracy / precision / recall / F1 / confusion matrix |

## Why cross-entropy beats MSE for classification

With **MSE + sigmoid**, the output gradient contains σ(z)(1 − σ(z)) — this vanishes near 0 or 1 (saturated neurons), killing learning. **Cross-entropy + softmax** algebraically cancels this term, giving a clean gradient of just `(ŷ − y)`.

## Backprop equations (key step)

```
dz2 = (ŷ - y) / n          # output delta
dW2 = a1.T @ dz2
db2 = dz2.sum(axis=0)

da1 = dz2 @ W2.T
dz1 = da1 * relu_grad(z1)  # hidden delta
dW1 = X.T @ dz1
db1 = dz1.sum(axis=0)
```

## Hyperparameter study

Explores sensitivity to:
- Hidden units: 5 / 10 / 20
- Learning rate: 0.001 / 0.01 / 0.05
- Momentum: 0.0 / 0.5 / 0.9 / 0.99

## Running

```bash
pip install numpy scikit-learn
python mlp_backprop.py
```

## Dataset

Iris (4 features, 3 classes) — simple enough to converge fast, complex enough to need multiclass softmax.

Results match scikit-learn's `MLPClassifier`, confirming the backprop math is correct.
