"""Simulated data with known group gaps, for examples and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_example(n: int = 6000, seed: int = 0, gaps: bool = True) -> pd.DataFrame:
    """Simulated school data where the true group gaps are known.

    Columns: ``income`` (household income index), ``distance_km`` (to school), ``parent_edu``
    (years of schooling), ``female`` (0/1), ``region`` (Mountain, Hill, Terai, Valley) and
    ``passed`` (0/1).

    With ``gaps=True`` the true model is (log-odds):

    * income: effect 2x stronger in Mountain than elsewhere
    * distance_km: hurts only in Mountain and Hill (none in Terai, Valley)
    * parent_edu: the same in every region (no gap)
    * female: no effect anywhere
    * baseline: Mountain 0.5 lower

    With ``gaps=False`` every region shares the same effects (useful to check for false alarms).
    The truth is stored in ``df.attrs["truth"]``.
    """
    rng = np.random.default_rng(seed)
    regions = np.array(["Mountain", "Hill", "Terai", "Valley"])
    region = rng.choice(regions, size=n, p=[0.15, 0.35, 0.35, 0.15])
    income = rng.gamma(2.0, 1.0, n) + np.where(region == "Valley", 1.0, 0.0)
    distance = rng.gamma(1.5, 1.2, n) + np.where(region == "Mountain", 1.5, 0.0)
    parent_edu = np.clip(rng.normal(7, 3, n), 0, 16).round()
    female = rng.integers(0, 2, n)
    z_inc = (income - 2.5) / 1.5
    beta_inc = np.full(n, 0.6)
    beta_dist = np.full(n, -0.35)
    base = np.zeros(n)
    if gaps:
        beta_inc = np.where(region == "Mountain", 1.2, 0.6)
        beta_dist = np.select([region == "Mountain", region == "Hill"], [-0.5, -0.35], 0.0)
        base = np.where(region == "Mountain", -0.5, 0.0)
    eta = 0.2 + base + beta_inc * z_inc + beta_dist * (distance - 2.0) + 0.15 * (parent_edu - 7)
    passed = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    df = pd.DataFrame({"income": income.round(2), "distance_km": distance.round(2),
                       "parent_edu": parent_edu, "female": female, "region": region, "passed": passed})
    df.attrs["truth"] = {
        "income": "2x stronger in Mountain" if gaps else "same everywhere",
        "distance_km": "only in Mountain and Hill" if gaps else "same everywhere",
        "parent_edu": "same everywhere", "female": "no effect",
        "baseline": "Mountain lower" if gaps else "same",
    }
    return df
