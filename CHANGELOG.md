# Changelog

## 0.2.0 (2026-12-02)

More power to find real gaps, with the same protection against false ones.

* **Fix:** with exactly two groups, each feature's gap was tested twice in the Holm correction
  ("A differs from overall" and "B differs from overall" are the same hypothesis), which made the
  tests twice as strict as intended. Each feature is now counted once.
* **Default ensemble size is now 20 models (was 10).** Uncertainty is estimated from 19 instead of
  9 degrees of freedom, which lowers the bar a real gap must clear. Fitting takes about twice as
  long; pass `n_models=10` for the old behaviour.
* New real-data example (`examples/student_performance.py`, UCI Student Performance data) and
  reproducible benchmarks (`benchmarks/`).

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
