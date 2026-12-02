# Changelog

## 0.1.1 (2026-12-02)

* Correct minimum versions: `numpy>=2.0` and `pandas>=2.2` (current Keras 3 requires NumPy 2).
* CI tests the oldest supported pandas on Python 3.10 with the PyTorch backend.

## 0.1.0 (2026-12-02)

First release.

* `GapNet`: interpretable neural network with shared per-feature networks and per-feature group gap
  networks, built on Keras 3 (TensorFlow, PyTorch or JAX).
* Bootstrap ensemble with out-of-bag early stopping; 95% intervals for every effect and gap.
* Student-t gap tests with Holm correction; reversals reported only with strong evidence.
* `gaps()`, `summary()`, `effects()`, `plot()`, `predict()`, `predict_proba()`, `score()`.
* `make_example()`: simulated data with known gaps (and a no-gap version for checking false alarms).
