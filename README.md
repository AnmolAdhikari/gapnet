# gapnet

[![PyPI](https://img.shields.io/pypi/v/gapnet.svg)](https://pypi.org/project/gapnet/)
[![CI](https://github.com/AnmolAdhikari/gapnet/actions/workflows/ci.yml/badge.svg)](https://github.com/AnmolAdhikari/gapnet/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/gapnet.svg)](https://pypi.org/project/gapnet/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**An interpretable neural network that tells you whether something affects one group more than another, and by how much.**

A normal neural network can predict who will fail an exam, but it can't tell you *why*, let alone
whether the reasons are different in different places. `gapnet` is built to answer exactly that:

> *"Low income hurts pass rates everywhere, but 1.6x more in Mountain districts. Distance to school
> matters in the Hills and hardly at all in the Valley. Parents' education matters the same everywhere."*

It is as accurate as a black-box network, every effect can be read and plotted directly (no SHAP
guesswork), and every gap comes with a confidence interval and a significance test. It is built on
**Keras 3**, so the same code runs on **TensorFlow, PyTorch or JAX**.

```bash
pip install "gapnet[jax,plot]"          # or gapnet[tensorflow] / gapnet[torch]
```

## Quick start

```python
from gapnet import GapNet, make_example

df = make_example()                      # simulated school data with known gaps
model = GapNet(group="region").fit(df, target="passed")
print(model.summary())
```

Real output:

```text
GapNet: 4 features x 4 groups of 'region' (binary, 20-model ensemble, effects in log-odds)
[GAP] baseline: otherwise identical people in 'Mountain' score lower (gap -0.81, 95% CI -1.08 to -0.54)
[GAP] distance_km: effect is 2.2x stronger in 'Hill' (-0.70 vs -0.33 overall; gap -0.38, 95% CI -0.51 to -0.25)
[GAP] income: effect is 1.7x stronger in 'Mountain' (+1.29 vs +0.78 overall; gap +0.51, 95% CI +0.23 to +0.79)
[GAP] baseline: otherwise identical people in 'Hill' score higher (gap +0.17, 95% CI +0.07 to +0.27)
[GAP] distance_km: effect is weak or absent in 'Terai' (-0.07 vs -0.33 overall; gap +0.26, 95% CI +0.10 to +0.42)
[GAP] distance_km: effect is weak or absent in 'Valley' (+0.14 vs -0.33 overall; gap +0.47, 95% CI +0.18 to +0.76)
[SAME] no evidence of a gap for: parent_edu, female
```

The data was simulated so that the truth is known: income matters twice as much in Mountain,
distance matters only in Mountain and Hill, parents' education is the same everywhere and gender has
no effect. `gapnet` found these gaps from the data alone and reported no false ones.

```python
model.plot("income")         # one curve per group, with 90% bands
model.gaps()                 # table: effect, overall, gap, 95% CI, Holm-adjusted p-value
model.effects("distance_km") # the curves as a DataFrame
model.predict_proba(new_df)  # it is still a normal predictive model
```

![Effect curves by region](https://raw.githubusercontent.com/AnmolAdhikari/gapnet/main/docs/effects.png)

## How it works

For a person in group *g*:

```
prediction = bias + b_g + Σ_j [ f_j(x_j) + δ_j(x_j, g) ]
```

* **f_j**: a small neural network per feature, the **shared effect** for everyone.
* **δ_j**: a small **gap network** per feature that takes the feature and a learned embedding of the
  group, and learns how that group's effect curve differs.
* **Shrinkage**: a penalty pulls gaps towards zero unless the data clearly supports them, much as
  multilevel (random-effects) models do, so small groups don't produce imaginary gaps.
* **Uncertainty**: a bootstrap ensemble (20 models by default, each with early stopping on its
  out-of-bag rows) gives every effect and gap a 95% interval.
* **Testing**: each gap gets a Student-t test across the ensemble, with Holm correction over all
  features and groups. A reversal is only reported when the group's own effect passes the same bar.

Because the model is additive, each feature's effect for each group is an exact curve you can plot,
not an after-the-fact approximation.

## Does it actually work?

**It finds the gaps that are there, and only those.** On the simulated data above (6,000 rows,
4 regions), at two different random seeds, it found the planted income gap in Mountain and the distance
gaps between Hill, Terai and Valley, and every gap it flagged was a real one. Smaller planted gaps
(distance in Mountain, where data at typical distances is sparse) were not always significant: with
shrinkage, `gapnet` errs on the side of saying "not enough evidence".

**It doesn't invent gaps that aren't there.** On data with *no* group differences (`make_example(gaps=False)`)
it reported **0 false gaps across 5 datasets** (4 x 6,000 rows, 1 x 1,500 rows). This is checked in
the test suite.

**It's as accurate as a black box.** Test-set AUC on the example data (70/30 split):

| Model | AUC | Explains group gaps? |
|---|---|---|
| Logistic regression | 0.745 | No |
| MLP, 2 x 64 (scikit-learn, black box) | 0.755 | No |
| **GapNet** | **0.753** | **Yes, with CIs and tests** |

## Real data: two Portuguese schools

[`examples/student_performance.py`](examples/student_performance.py) uses the public UCI
Student Performance data (649 students, CC BY 4.0). At one school (MS) 70% of students pass the
Portuguese course; at the other (GP) 92% do. MS also has far more rural students (53% vs 18%).
Is MS behind because its students differ, or because the same student does worse there?

```python
model = GapNet(group="school").fit(df, target="passed")
print(model.summary())
```

```text
GapNet: 12 features x 2 groups of 'school' (binary, 20-model ensemble, effects in log-odds)
[GAP] baseline: otherwise identical people in 'GP' score higher (gap +0.71, 95% CI +0.53 to +0.90)
[GAP] baseline: otherwise identical people in 'MS' score lower (gap -1.34, 95% CI -1.69 to -0.98)
[SAME] no evidence of a gap for: failures, higher, studytime, absences, Medu, Fedu, traveltime, internet, schoolsup, goout, age, female
```

Past failures, plans for higher education, study time and the rest matter the same at both
schools, but the same student is less likely to pass at MS. A standard logistic regression agrees
(MS vs GP: -2.00 log-odds, 95% CI -2.60 to -1.39; gapnet's difference is 2.05).

![School gaps](https://raw.githubusercontent.com/AnmolAdhikari/gapnet/main/docs/student_school_gaps.png)

## What `gaps()` reports

| column | meaning |
|---|---|
| `effect` | change in the outcome when the feature moves from its 25th to 75th percentile (numeric) or from the reference level to this level (categorical), in this group. Log-odds for binary targets, outcome units for regression |
| `overall` | the size-weighted average effect across groups |
| `gap`, `gap_lower`, `gap_upper` | `effect - overall` with a 95% interval |
| `p`, `p_adj`, `significant` | Student-t test across the ensemble, Holm-adjusted |
| `ratio` | `effect / overall` when they share a sign ("2x stronger") |
| `(baseline)` rows | otherwise identical people (all features at their median / reference level) in different groups |

## Works on any data with groups

Nothing is specific to schools or Nepal. A few examples:

* **Health**: does smoking raise risk more for women than for men?
* **Business**: does a price change hit sales harder in one region?
* **HR and fairness**: does experience affect salary differently by department or gender?
* **Agriculture**: does rainfall matter more for some districts or crops?
* **Policy**: where should a programme go, given where a factor matters most?

Numeric, boolean and categorical features are handled automatically (categoricals are one-hot encoded
against their first level; missing numeric values are filled with the median and you are warned).
Targets can be binary (any two values) or numeric.

## Choosing a backend

`gapnet` uses whichever backend Keras is set to. Set it before importing:

```python
import os
os.environ["KERAS_BACKEND"] = "jax"      # or "tensorflow" / "torch"
```

## Options

```python
GapNet(group, task="auto", n_models=20, hidden=(32, 32), gap_hidden=16, embed_dim=4,
       gap_penalty=0.03, epochs=300, batch_size=256, learning_rate=3e-3, patience=20,
       random_state=0, verbose=0)
```

* `gap_penalty`: higher means a gap needs more evidence before it shows up.
* `n_models`: more models give tighter, more reliable intervals; below 5 the tests have little power.

## Limitations (v0.1)

* One grouping column at a time (intersections like region x gender: combine them into one column).
* Effects are additive across features; interactions *between* features are not modelled yet.
* Curves are least certain at the extremes of a feature's range, where there is little data. Read the
  bands, not just the lines.
* Binary and regression targets only (no multi-class yet).

## Related work

`gapnet` builds on Neural Additive Models (Agarwal et al., 2021), varying-coefficient models
(Hastie & Tibshirani, 1993) and multilevel models. Its contribution is a single neural model that learns
*group-specific* effect curves with shrinkage and reports the gaps with uncertainty and multiple-testing
control.

## Also by the author

* [simpsonscan](https://github.com/AnmolAdhikari/simpsonscan): find Simpson's paradoxes in your data
* [chartaudit](https://github.com/AnmolAdhikari/chartaudit): catch misleading charts (lie factor, data-ink, Anscombe)
* [pandas-mergeguard](https://github.com/AnmolAdhikari/mergeguard): predict and audit pandas merges before they break

## Citation

If you use gapnet in research, please cite:

```
Adhikari, A. (2026). gapnet: an interpretable neural network for group-specific effects (v0.1.1).
https://github.com/AnmolAdhikari/gapnet
```

MIT licensed. Contributions welcome.
