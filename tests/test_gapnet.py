import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import warnings

import numpy as np
import pandas as pd
import pytest

from gapnet import GapNet, make_example
from gapnet._core import _holm

FAST = dict(n_models=5, epochs=60, patience=8, random_state=0)


@pytest.fixture(scope="module")
def fitted():
    df = make_example(n=5000, seed=0)
    return GapNet(group="region", n_models=10, epochs=150, patience=12).fit(df, target="passed"), df


# ---------------------------------------------------------------- data
def test_make_example_shapes_and_truth():
    df = make_example(n=500, seed=1)
    assert list(df.columns) == ["income", "distance_km", "parent_edu", "female", "region", "passed"]
    assert len(df) == 500
    assert set(df["passed"].unique()) <= {0, 1}
    assert set(df["region"]) == {"Mountain", "Hill", "Terai", "Valley"}
    assert "income" in df.attrs["truth"]


def test_make_example_is_reproducible():
    pd.testing.assert_frame_equal(make_example(n=200, seed=3), make_example(n=200, seed=3))


# ---------------------------------------------------------------- fit / predict
def test_fit_detects_binary_and_predicts(fitted):
    m, df = fitted
    assert m.task_ == "binary"
    pred = m.predict(df)
    assert set(np.unique(pred)) <= {0, 1}
    proba = m.predict_proba(df)
    assert proba.shape == (len(df), 2)
    np.testing.assert_allclose(proba.sum(1), 1, atol=1e-6)
    assert m.score(df.drop(columns="passed"), df["passed"]) > 0.6


def test_fit_with_x_y_matches_target_api():
    df = make_example(n=800, seed=2)
    a = GapNet(group="region", **FAST).fit(df, target="passed")
    b = GapNet(group="region", **FAST).fit(df.drop(columns="passed"), df["passed"])
    np.testing.assert_allclose(a.predict_proba(df)[:, 1], b.predict_proba(df)[:, 1], atol=1e-5)


def test_regression_task_and_units():
    rng = np.random.default_rng(0)
    n = 1500
    g = rng.choice(["a", "b"], n)
    x = rng.normal(size=n)
    y = 100 + np.where(g == "a", 10, 2) * x + rng.normal(0, 1, n)
    df = pd.DataFrame({"x": x, "g": g, "y": y})
    m = GapNet(group="g", **FAST).fit(df, target="y")
    assert m.task_ == "regression"
    assert m.score(df, df["y"]) > 0.8
    t = m.gaps(show="all").set_index(["feature", "group"])
    # effect is in outcome units: IQR of x is ~1.35, so slopes 10 and 2 give ~13.5 and ~2.7
    assert t.loc[("x", "a"), "effect"] > 2.5 * t.loc[("x", "b"), "effect"]
    assert bool(t.loc[("x", "a"), "significant"])


def test_string_target_classes():
    df = make_example(n=800, seed=4)
    df["passed"] = df["passed"].map({0: "fail", 1: "pass"})
    m = GapNet(group="region", **FAST).fit(df, target="passed")
    assert list(m.classes_) == ["fail", "pass"]
    assert set(m.predict(df)) <= {"fail", "pass"}


def test_categorical_and_bool_features_are_encoded():
    df = make_example(n=900, seed=5)
    df["school"] = np.where(df.index % 3 == 0, "public", np.where(df.index % 3 == 1, "private", "community"))
    df["female"] = df["female"].astype(bool)
    m = GapNet(group="region", **FAST).fit(df, target="passed")
    assert "school=private" in m.feature_names_ and "school=public" in m.feature_names_
    assert "school=community" not in m.feature_names_  # reference level
    kinds = {c.name: c.kind for c in m.columns_}
    assert kinds["female"] == "binary" and kinds["income"] == "numeric"


def test_missing_numeric_values_are_filled_with_warning():
    df = make_example(n=800, seed=6)
    df.loc[::10, "income"] = np.nan
    with pytest.warns(UserWarning, match="median"):
        m = GapNet(group="region", **FAST).fit(df, target="passed")
    assert np.isfinite(m.predict_proba(df)).all()


def test_rows_with_missing_target_are_dropped():
    df = make_example(n=800, seed=7).astype({"passed": float})
    df.loc[:9, "passed"] = np.nan
    with pytest.warns(UserWarning, match="dropping 10 rows"):
        GapNet(group="region", **FAST).fit(df, target="passed")


# ---------------------------------------------------------------- errors
def test_errors():
    df = make_example(n=300, seed=8)
    with pytest.raises(KeyError, match="group column"):
        GapNet(group="nope").fit(df, target="passed")
    with pytest.raises(KeyError, match="target"):
        GapNet(group="region").fit(df, target="nope")
    with pytest.raises(ValueError, match="no target"):
        GapNet(group="region").fit(df)
    with pytest.raises(TypeError):
        GapNet(group="region").fit(df.to_numpy(), df["passed"])
    with pytest.raises(ValueError, match="at least 2 groups"):
        GapNet(group="region").fit(df.assign(region="x"), target="passed")
    with pytest.raises(ValueError, match="task"):
        GapNet(group="region", task="multi").fit(df, target="passed")
    with pytest.raises(RuntimeError, match="fit"):
        GapNet(group="region").gaps()
    big = df.assign(city=[f"c{i % 40}" for i in range(len(df))])
    with pytest.raises(ValueError, match="categories"):
        GapNet(group="region").fit(big, target="passed")


def test_unknown_group_at_predict(fitted):
    m, df = fitted
    with pytest.raises(ValueError, match="unknown group"):
        m.predict(df.assign(region="Mars"))


def test_predict_proba_not_for_regression():
    df = pd.DataFrame({"x": np.arange(100.0), "g": ["a", "b"] * 50, "y": np.arange(100.0)})
    m = GapNet(group="g", **FAST).fit(df, target="y")
    with pytest.raises(AttributeError):
        m.predict_proba(df)


# ---------------------------------------------------------------- gaps / effects
def test_gaps_table_structure(fitted):
    m, _ = fitted
    t = m.gaps(show="all")
    expected = {"feature", "group", "n", "effect", "effect_lower", "effect_upper", "effect_p", "overall",
                "gap", "gap_lower", "gap_upper",
                "t", "p", "p_adj", "significant", "ratio"}
    assert expected <= set(t.columns)
    assert len(t) == (len(m.feature_names_) + 1) * len(m.groups_)
    assert (t["p_adj"] >= t["p"] - 1e-12).all()
    assert (t["gap_lower"] <= t["gap"]).all() and (t["gap"] <= t["gap_upper"]).all()
    assert (t["effect_lower"] <= t["effect"]).all() and (t["effect"] <= t["effect_upper"]).all()
    # gaps of each feature, weighted by group size, average to zero
    w = m.group_sizes_ / m.group_sizes_.sum()
    for _, d in t.groupby("feature"):
        assert abs(float((d.set_index("group")["gap"] * w).sum())) < 1e-6
    sig = m.gaps()
    assert sig["significant"].all()
    with pytest.raises(ValueError):
        m.gaps(show="some")


def test_recovers_known_gaps(fitted):
    m, _ = fitted
    t = m.gaps(show="all").set_index(["feature", "group"])
    e = t["effect"]
    # income: twice as strong in Mountain
    assert e["income", "Mountain"] > 1.4 * e["income", "Hill"]
    # distance hurts in Hill, much less in Terai/Valley
    assert e["distance_km", "Hill"] < e["distance_km", "Terai"] - 0.2
    # Mountain baseline lower
    assert t.loc[("(baseline)", "Mountain"), "gap"] < 0
    assert bool(t.loc[("(baseline)", "Mountain"), "significant"])


def test_no_false_alarms_without_gaps():
    df = make_example(n=3000, seed=21, gaps=False)
    m = GapNet(group="region", **FAST).fit(df, target="passed")
    t = m.gaps(show="all")
    assert not t[t.feature != "(baseline)"]["significant"].any()


def test_effects_curves(fitted):
    m, _ = fitted
    eff = m.effects("income")
    assert list(eff.columns) == ["value", "group", "effect", "lower", "upper"]
    assert eff["group"].nunique() == 4
    assert (eff["lower"] <= eff["upper"]).all()
    # income helps: curve rises from low to high income in every group
    for _, d in eff.groupby("group"):
        assert d["effect"].iloc[-1] > d["effect"].iloc[0]
    with pytest.raises(KeyError):
        m.effects("nope")


def test_effects_accepts_source_name_for_single_dummy():
    df = make_example(n=900, seed=9)
    df["urban"] = np.where(df.index % 2 == 0, "yes", "no")
    m = GapNet(group="region", **FAST).fit(df, target="passed")
    assert m.effects("urban")["value"].nunique() == 2


def test_summary_text(fitted):
    m, _ = fitted
    s = m.summary()
    assert s.startswith("GapNet: 4 features x 4 groups of 'region'")
    assert "[GAP]" in s
    assert "Mountain" in s


def test_summary_does_not_overclaim_reversal(fitted):
    m, _ = fitted
    # distance has no true effect in Valley: it must never be reported as a reversal
    line = [x for x in m.summary().splitlines() if "distance_km" in x and "Valley" in x]
    assert not line or "reversed" not in line[0]


def test_summary_when_no_gaps():
    df = make_example(n=1500, seed=22, gaps=False)
    df["region"] = np.where(df.index % 2 == 0, "A", "B")
    m = GapNet(group="region", **FAST).fit(df, target="passed")
    assert "no evidence of a gap" in m.summary()


def test_plot(fitted):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    m, _ = fitted
    ax = m.plot("income")
    assert len(ax.lines) == 4
    ax2 = m.plot("female")
    assert ax2.get_xlabel() == "region"


def test_repr(fitted):
    m, _ = fitted
    assert "fitted, 4 groups" in repr(m)
    assert "not fitted" in repr(GapNet(group="g"))


def test_small_group_warning():
    df = make_example(n=600, seed=10)
    df.loc[df.index[:5], "region"] = "Island"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        GapNet(group="region", **FAST).fit(df, target="passed")
    assert any("small groups" in str(r.message) for r in rec)


def test_holm():
    adj = _holm(np.array([0.01, 0.04, 0.03, 0.5]))
    np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.5])
    assert _holm(np.array([])).size == 0


def test_t_distribution_helpers():
    from gapnet._core import _t_crit, _t_two_sided_p

    assert abs(_t_two_sided_p(1.96, 10_000) - 0.05) < 1e-3
    assert abs(_t_two_sided_p(4.303, 2) - 0.05) < 1e-3
    assert abs(_t_crit(7) - 2.365) < 1e-3
    assert _t_two_sided_p(0.0, 5) == pytest.approx(1.0)


def test_n_models_validation():
    df = make_example(n=300, seed=1)
    with pytest.raises(ValueError, match="at least 2"):
        GapNet(group="region", n_models=1).fit(df, target="passed")


def test_two_groups_counts_each_feature_once_in_holm():
    df = make_example(n=1500, seed=4)
    df = df[df["region"].isin(["Hill", "Terai"])]
    m = GapNet(group="region", **FAST).fit(df, target="passed")
    tab = m.gaps(show="all")
    # both rows of a feature are the same hypothesis: identical raw and adjusted p-values
    per_feature = tab.groupby("feature")
    for col in ("p", "p_adj"):
        spread = per_feature[col].max() - per_feature[col].min()
        assert (spread < 1e-9).all()
    first = tab[tab["group"] == m.groups_[0]].set_index("feature")
    expected = _holm(first["p"].to_numpy())
    np.testing.assert_allclose(first["p_adj"].to_numpy(), expected)


def test_default_ensemble_size_is_20():
    assert GapNet(group="g").n_models == 20
