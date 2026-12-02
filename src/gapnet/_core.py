"""GapNet: an interpretable neural network that finds how feature effects differ between groups."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_MAX_LEVELS = 30


def _betacf(a, b, x, itmax=300, eps=3e-14):
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_two_sided_p(t, df):
    """Two-sided p-value of Student's t with ``df`` degrees of freedom."""
    if not math.isfinite(t):
        return 0.0
    return _betainc(df / 2.0, 0.5, df / (df + t * t))


def _t_crit(df, level=0.95):
    """Two-sided critical value of Student's t (bisection on the p-value)."""
    target = 1.0 - level
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_two_sided_p(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _holm(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


@dataclass
class _Column:
    name: str          # model column name (e.g. "income" or "school=GP")
    source: str        # original DataFrame column
    kind: str          # "numeric" | "binary"
    mean: float = 0.0
    std: float = 1.0
    level: object = None
    grid: np.ndarray = field(default=None, repr=False)   # in original units
    lo: float = 0.0    # values used for the summary effect (original units)
    hi: float = 1.0


class GapNet:
    """Interpretable neural network that measures how each feature's effect differs between groups.

    The model is ``eta = bias + b_group + sum_j [ f_j(x_j) + delta_j(x_j, group) ]``:
    a shared small network per feature, plus a per-feature *gap network* that learns how each
    group's effect curve differs. Gaps are shrunk towards zero unless the data supports them, and
    every gap gets a confidence interval and a test from a bootstrap ensemble.

    Parameters
    ----------
    group : str
        Column holding the groups to compare (e.g. ``"province"``, ``"gender"``).
    task : {"auto", "regression", "binary"}
        ``"auto"`` picks ``"binary"`` for a 0/1 or two-valued target, else ``"regression"``.
    n_models : int
        Size of the bootstrap ensemble used for confidence intervals and tests.
    hidden : tuple of int
        Hidden layer sizes of each shared feature network.
    gap_hidden : int
        Hidden size of each gap network.
    embed_dim : int
        Size of the learned group embedding.
    gap_penalty : float
        Strength of the shrinkage on gaps. Higher means gaps need more evidence.
    epochs, batch_size, learning_rate, patience : training settings (early stopping on out-of-bag rows).
    random_state : int
    verbose : int
        0 silent, 1 one line per ensemble member.
    """

    def __init__(self, group, task="auto", n_models=20, hidden=(32, 32), gap_hidden=16, embed_dim=4,
                 gap_penalty=0.03, epochs=300, batch_size=256, learning_rate=3e-3, patience=20,
                 random_state=0, verbose=0):
        self.group = group
        self.task = task
        self.n_models = int(n_models)
        self.hidden = tuple(hidden)
        self.gap_hidden = gap_hidden
        self.embed_dim = embed_dim
        self.gap_penalty = gap_penalty
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose
        self._fitted = False

    # ------------------------------------------------------------------ preprocessing
    def _learn_columns(self, X: pd.DataFrame):
        cols = []
        for c in X.columns:
            if c == self.group:
                continue
            s = X[c]
            if pd.api.types.is_bool_dtype(s):
                s = s.astype(float)
            if pd.api.types.is_numeric_dtype(s):
                vals = s.dropna().astype(float)
                if vals.empty:
                    raise ValueError(f"column {c!r} has no non-missing values")
                uniq = np.unique(vals)
                if len(uniq) <= 2 and set(uniq) <= {0.0, 1.0}:
                    cols.append(_Column(c, c, "binary", 0.0, 1.0, grid=np.array([0.0, 1.0]), lo=0.0, hi=1.0))
                else:
                    mu, sd = float(vals.mean()), float(vals.std(ddof=0)) or 1.0
                    q = np.quantile(vals, [0.02, 0.25, 0.75, 0.98])
                    grid = np.linspace(q[0], q[3], 60)
                    lo, hi = float(q[1]), float(q[2])
                    if lo == hi:
                        lo, hi = float(vals.min()), float(vals.max())
                    cols.append(_Column(c, c, "numeric", mu, sd, grid=grid, lo=lo, hi=hi))
            else:
                levels = pd.Series(s.dropna().unique())
                try:
                    levels = levels.sort_values()
                except TypeError:
                    levels = levels.astype(str).sort_values()
                levels = list(levels)
                if len(levels) > _MAX_LEVELS:
                    raise ValueError(f"column {c!r} has {len(levels)} categories; at most {_MAX_LEVELS} "
                                     "are supported. Group rare levels or drop the column.")
                for lev in levels[1:]:  # first level is the reference
                    cols.append(_Column(f"{c}={lev}", c, "binary", 0.0, 1.0, level=lev,
                                        grid=np.array([0.0, 1.0]), lo=0.0, hi=1.0))
        if not cols:
            raise ValueError("no feature columns left besides the group column")
        self.columns_ = cols

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.columns_)), dtype="float32")
        for j, col in enumerate(self.columns_):
            s = X[col.source]
            if col.level is not None:
                v = (s == col.level).astype(float).to_numpy()
            else:
                v = pd.to_numeric(s.astype(float) if pd.api.types.is_bool_dtype(s) else s,
                                  errors="coerce").to_numpy(dtype=float)
                if np.isnan(v).any():
                    fill = self._fill_[col.name]
                    v = np.where(np.isnan(v), fill, v)
            out[:, j] = (v - col.mean) / col.std
        return out

    def _encode_groups(self, g: pd.Series) -> np.ndarray:
        idx = pd.Index(self.groups_)
        codes = idx.get_indexer(g)
        if (codes < 0).any():
            unknown = sorted(set(g[codes < 0].astype(str)))[:5]
            raise ValueError(f"unknown group(s) in {self.group!r}: {unknown}")
        return codes.astype("int32")

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None, *, target=None):
        """Fit the model.

        Either ``fit(df, target="col")`` or ``fit(X, y)``. ``X`` must contain the group column.
        """
        import keras

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if target is not None:
            if y is not None:
                raise ValueError("pass either y or target=, not both")
            if target not in X.columns:
                raise KeyError(f"target column {target!r} not found")
            y = X[target]
            X = X.drop(columns=[target])
        if y is None:
            raise ValueError("no target given: use fit(df, target='col') or fit(X, y)")
        if self.group not in X.columns:
            raise KeyError(f"group column {self.group!r} not found in X")
        y = pd.Series(np.asarray(y), index=X.index)
        keep = y.notna() & X[self.group].notna()
        if not keep.all():
            warnings.warn(f"dropping {int((~keep).sum())} rows with missing target or group", stacklevel=2)
        X, y = X.loc[keep], y.loc[keep]

        # task + target encoding
        task = self.task
        uniq = pd.unique(y)
        if task == "auto":
            task = "binary" if len(uniq) == 2 else "regression"
        if task == "binary":
            if len(uniq) != 2:
                raise ValueError(f"binary task needs exactly 2 target values, got {len(uniq)}")
            try:
                classes = sorted(uniq)
            except TypeError:
                classes = sorted(uniq, key=str)
            self.classes_ = np.array(classes)
            yv = (y.to_numpy() == classes[1]).astype("float32")
            self.y_mean_, self.y_std_ = 0.0, 1.0
        elif task == "regression":
            yv = pd.to_numeric(y, errors="raise").to_numpy(dtype=float)
            self.y_mean_, self.y_std_ = float(yv.mean()), float(yv.std()) or 1.0
            yv = ((yv - self.y_mean_) / self.y_std_).astype("float32")
        else:
            raise ValueError("task must be 'auto', 'regression' or 'binary'")
        self.task_ = task

        # groups
        g = X[self.group]
        counts = g.value_counts()
        try:
            self.groups_ = list(counts.index.sort_values())
        except TypeError:
            self.groups_ = sorted(counts.index, key=str)
        self.group_sizes_ = counts.reindex(self.groups_).astype(int)
        if len(self.groups_) < 2:
            raise ValueError("need at least 2 groups to compare")
        small = self.group_sizes_[self.group_sizes_ < 30]
        if len(small):
            warnings.warn(f"small groups (<30 rows) will have wide intervals: {list(small.index)}",
                          stacklevel=2)
        gv = self._encode_groups(g)

        # features
        self._learn_columns(X)
        self._fill_ = {}
        for col in self.columns_:
            if col.kind == "numeric":
                s = pd.to_numeric(X[col.source], errors="coerce")
                if s.isna().any():
                    n_miss = int(s.isna().sum())
                    warnings.warn(f"{col.source!r}: {n_miss} missing values filled with the median",
                                  stacklevel=2)
                self._fill_[col.name] = float(s.median())
        xv = self._transform(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_ = [c.name for c in self.columns_]

        # bootstrap ensemble, stratified by group, early stopping on out-of-bag rows
        rng = np.random.default_rng(self.random_state)
        n = len(xv)
        if self.n_models < 2:
            raise ValueError("n_models must be at least 2 to estimate uncertainty")
        if self.n_models < 5:
            warnings.warn("with fewer than 5 models the gap tests have little power; 8+ is recommended",
                          stacklevel=2)
        self.models_ = []
        self.histories_ = []
        by_group = [np.flatnonzero(gv == k) for k in range(len(self.groups_))]
        for m in range(self.n_models):
            boot = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_group])
            oob = np.setdiff1d(np.arange(n), boot)
            if len(oob) < 10:
                oob = rng.choice(n, size=max(10, n // 10), replace=False)
            keras.utils.set_random_seed(int(self.random_state) * 1000 + m)
            model = self._build_model()
            loss = (keras.losses.BinaryCrossentropy(from_logits=True) if task == "binary"
                    else keras.losses.MeanSquaredError())
            model.compile(optimizer=keras.optimizers.Adam(self.learning_rate), loss=loss)
            stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience,
                                                 restore_best_weights=True)
            hist = model.fit([xv[boot], gv[boot]], yv[boot],
                             validation_data=([xv[oob], gv[oob]], yv[oob]),
                             epochs=self.epochs, batch_size=self.batch_size, shuffle=True,
                             callbacks=[stop], verbose=0)
            self.models_.append(model)
            self.histories_.append(hist.history)
            if self.verbose:
                print(f"gapnet: model {m + 1}/{self.n_models} trained "
                      f"({len(hist.history['loss'])} epochs, val loss {min(hist.history['val_loss']):.4f})")
        self._fitted = True
        self._cache = {}
        return self

    def _build_model(self):
        from ._layers import GapNetModel

        return GapNetModel(len(self.columns_), len(self.groups_), hidden=self.hidden,
                           gap_hidden=self.gap_hidden, embed_dim=self.embed_dim,
                           gap_penalty=self.gap_penalty)

    def _check(self):
        if not self._fitted:
            raise RuntimeError("call fit() first")

    # ------------------------------------------------------------------ prediction
    def _eta(self, X: pd.DataFrame) -> np.ndarray:
        self._check()
        xv = self._transform(X)
        gv = self._encode_groups(X[self.group])
        preds = [np.asarray(m.predict([xv, gv], verbose=0, batch_size=4096)) for m in self.models_]
        return np.mean(preds, axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicted values (regression) or class labels (binary)."""
        eta = self._eta(X)
        if self.task_ == "binary":
            return np.where(eta > 0, self.classes_[1], self.classes_[0])
        return eta * self.y_std_ + self.y_mean_

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities ``(n, 2)`` for a binary task."""
        if self.task_ != "binary":
            raise AttributeError("predict_proba is only available for binary tasks")
        p1 = 1.0 / (1.0 + np.exp(-self._eta(X)))
        return np.column_stack([1 - p1, p1])

    def score(self, X: pd.DataFrame, y) -> float:
        """Accuracy (binary) or R² (regression)."""
        y = np.asarray(y)
        if self.task_ == "binary":
            return float(np.mean(self.predict(X) == y))
        pred = self.predict(X)
        return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))

    # ------------------------------------------------------------------ effects
    def _contrib(self, model, xv, g_index):
        import keras

        gv = np.full(len(xv), g_index, dtype="int32")
        contrib, gb = model.contributions(keras.ops.convert_to_tensor(xv), keras.ops.convert_to_tensor(gv))
        return keras.ops.convert_to_numpy(contrib), keras.ops.convert_to_numpy(gb)

    def _curves(self):
        """Effect curves per model, group and feature, all centred so the curves are comparable.

        Returns dict feature -> array (n_models, n_groups, grid_len) in output units, plus baselines.
        """
        if "curves" in self._cache:
            return self._cache["curves"]
        cols = self.columns_
        length = max(len(c.grid) for c in cols)
        raw = np.zeros((len(cols), length))
        for j, c in enumerate(cols):
            gr = np.resize(c.grid, length) if len(c.grid) < length else c.grid
            raw[j] = gr
        xv = ((raw - np.array([c.mean for c in cols])[:, None]) / np.array([c.std for c in cols])[:, None]).T
        xv = xv.astype("float32")
        # reference row: medians / zeros, used to anchor the curves and for baseline gaps
        ref_raw = np.array([self._fill_.get(c.name, 0.0) if c.kind == "numeric" else 0.0 for c in cols])
        ref = (((ref_raw - [c.mean for c in cols]) / [c.std for c in cols])[None, :]).astype("float32")
        n_m, n_g = len(self.models_), len(self.groups_)
        curves = {c.name: np.zeros((n_m, n_g, len(c.grid))) for c in cols}
        base = np.zeros((n_m, n_g))
        scale = self.y_std_
        for m, model in enumerate(self.models_):
            for k in range(n_g):
                con, _ = self._contrib(model, xv, k)
                rcon, rgb = self._contrib(model, ref, k)
                for j, c in enumerate(cols):
                    curves[c.name][m, k] = (con[: len(c.grid), j] - rcon[0, j]) * scale
                base[m, k] = (rgb[0] + rcon[0].sum()) * scale
        self._cache["curves"] = (curves, base)
        return curves, base

    def _summary_effects(self):
        """Effect of moving each feature from lo to hi (IQR for numeric, 0->1 for binary).

        Returns array (n_models, n_groups, n_features) and baselines (n_models, n_groups).
        """
        if "eff" in self._cache:
            return self._cache["eff"]
        cols = self.columns_
        n_m, n_g, p = len(self.models_), len(self.groups_), len(cols)
        lo = np.array([[(c.lo - c.mean) / c.std for c in cols]], dtype="float32")
        hi = np.array([[(c.hi - c.mean) / c.std for c in cols]], dtype="float32")
        eff = np.zeros((n_m, n_g, p))
        for m, model in enumerate(self.models_):
            for k in range(n_g):
                clo, _ = self._contrib(model, lo, k)
                chi, _ = self._contrib(model, hi, k)
                eff[m, k] = (chi[0] - clo[0]) * self.y_std_
        _, base = self._curves()
        self._cache["eff"] = (eff, base)
        return eff, base

    def effects(self, feature: str) -> pd.DataFrame:
        """Effect curve of one feature for every group: columns value, group, effect, lower, upper.

        Curves are relative to the feature's median (numeric) or reference level (categorical).
        """
        self._check()
        names = {c.name: c for c in self.columns_}
        if feature not in names:
            sources = [c.name for c in self.columns_ if c.source == feature]
            if len(sources) == 1:
                feature = sources[0]
            else:
                raise KeyError(f"unknown feature {feature!r}; available: {list(names)}")
        c = names[feature]
        curves, _ = self._curves()
        arr = curves[feature]  # (models, groups, grid)
        rows = []
        for k, gname in enumerate(self.groups_):
            mean = arr[:, k].mean(0)
            lo_, hi_ = np.quantile(arr[:, k], [0.05, 0.95], axis=0) if arr.shape[0] > 1 else (mean, mean)
            for i, v in enumerate(c.grid):
                rows.append((v, gname, mean[i], lo_[i], hi_[i]))
        return pd.DataFrame(rows, columns=["value", "group", "effect", "lower", "upper"])

    def gaps(self, alpha: float = 0.05, show: str = "significant") -> pd.DataFrame:
        """Table of group gaps, one row per (feature, group), largest evidence first.

        ``effect`` is the change in the outcome (log-odds for binary tasks) when the feature moves from
        its 25th to 75th percentile (numeric) or from the reference level to this level (categorical),
        for that group. ``overall`` is the size-weighted average across groups. ``gap = effect - overall``,
        with a 95% interval and a Student-t test (``n_models - 1`` degrees of freedom) across the
        bootstrap ensemble, and Holm-adjusted p-values.
        ``effect_lower``/``effect_upper``/``effect_p`` describe the group's own effect.
        The ``(baseline)`` rows compare otherwise identical people (all features at their median /
        reference level) in different groups.

        ``show``: ``"significant"`` (default), or ``"all"``.
        """
        self._check()
        eff, base = self._summary_effects()
        w = self.group_sizes_.to_numpy(dtype=float)
        w = w / w.sum()
        n_m = eff.shape[0]
        dof = max(n_m - 1, 1)
        tcrit = _t_crit(dof)
        rows = []

        def add(feature, values):  # values: (n_models, n_groups)
            overall = values @ w                     # (n_models,)
            gap = values - overall[:, None]
            for k, gname in enumerate(self.groups_):
                gm = gap[:, k]
                mu = float(gm.mean())
                sd = float(gm.std(ddof=1)) if n_m > 1 else float("nan")
                z = mu / sd if sd and sd > 0 else 0.0
                p = _t_two_sided_p(abs(z), dof) if n_m > 1 else float("nan")
                ev = values[:, k]
                esd = float(ev.std(ddof=1)) if n_m > 1 else float("nan")
                rows.append({
                    "feature": feature, "group": gname, "n": int(self.group_sizes_.iloc[k]),
                    "effect": float(ev.mean()), "effect_lower": float(ev.mean()) - tcrit * esd,
                    "effect_upper": float(ev.mean()) + tcrit * esd,
                    "effect_p": (_t_two_sided_p(abs(ev.mean()) / esd, dof) if esd and esd > 0 else 1.0)
                    if n_m > 1 else float("nan"),
                    "overall": float(overall.mean()),
                    "gap": mu, "gap_lower": mu - tcrit * sd, "gap_upper": mu + tcrit * sd,
                    "t": z, "p": p,
                })

        add("(baseline)", base - (base @ w)[:, None])
        for j, c in enumerate(self.columns_):
            add(c.name, eff[:, :, j])
        df = pd.DataFrame(rows)
        p_all = df["p"].fillna(1.0).to_numpy()
        if len(self.groups_) == 2:
            # With two groups, "A differs from overall" and "B differs from overall" are the same
            # hypothesis (the gaps are exact multiples of each other), so count each feature once.
            first = (df["group"] == self.groups_[0]).to_numpy()
            adj_first = dict(zip(df.loc[first, "feature"], _holm(p_all[first]), strict=True))
            df["p_adj"] = df["feature"].map(adj_first).to_numpy()
        else:
            df["p_adj"] = _holm(p_all)
        df["significant"] = df["p_adj"] < alpha
        same_sign = np.sign(df["effect"]) == np.sign(df["overall"])
        usable = same_sign & (df["overall"].abs() > 1e-9) & (df["feature"] != "(baseline)")
        df["ratio"] = np.where(usable, df["effect"] / df["overall"].where(df["overall"] != 0), np.nan)
        df = df.sort_values(["significant", "t"], ascending=[False, False], key=lambda s: s.abs()
                            if s.name == "t" else s).reset_index(drop=True)
        if show == "significant":
            df = df[df["significant"]].reset_index(drop=True)
        elif show != "all":
            raise ValueError("show must be 'significant' or 'all'")
        return df

    def summary(self, alpha: float = 0.05) -> str:
        """Plain-English summary of the significant gaps."""
        self._check()
        tab = self.gaps(alpha=alpha, show="all")
        unit = "log-odds" if self.task_ == "binary" else "outcome units"
        lines = [f"GapNet: {len(self.columns_)} features x {len(self.groups_)} groups of {self.group!r} "
                 f"({self.task_}, {len(self.models_)}-model ensemble, effects in {unit})"]
        sig = tab[tab["significant"]]
        if sig.empty:
            lines.append("No significant group gaps found: feature effects look the same in every group.")
        for _, r in sig.iterrows():
            ci = f"gap {r.gap:+.2f}, 95% CI {r.gap_lower:+.2f} to {r.gap_upper:+.2f}"
            if r.feature == "(baseline)":
                word = "higher" if r.gap > 0 else "lower"
                lines.append(f"[GAP] baseline: otherwise identical people in {r.group!r} score {word} ({ci})")
                continue
            # a group's own effect counts as non-zero only at the same (Bonferroni) standard as the gaps
            effect_zero = not (r.effect_p * len(tab) < alpha)
            if np.isfinite(r.ratio) and r.ratio >= 1:
                how = f"{r.ratio:.1f}x stronger"
            elif effect_zero:
                how = "weak or absent"
            elif np.isfinite(r.ratio) and r.ratio > 0:
                how = f"{1 / r.ratio:.1f}x weaker"
            elif np.sign(r.effect) != np.sign(r.overall):
                how = "reversed in direction"
            else:
                how = "different"
            lines.append(f"[GAP] {r.feature}: effect is {how} in {r.group!r} "
                         f"({r.effect:+.2f} vs {r.overall:+.2f} overall; {ci})")
        same = [f for f in self.feature_names_ if f not in set(sig["feature"])]
        if same:
            lines.append("[SAME] no evidence of a gap for: " + ", ".join(same))
        return "\n".join(lines)

    def plot(self, feature: str, ax=None):
        """Plot the effect curve of ``feature`` for every group with 90% bands. Needs matplotlib."""
        from ._plot import plot_effects

        return plot_effects(self, feature, ax=ax)

    def __repr__(self):
        state = f"fitted, {len(self.groups_)} groups" if self._fitted else "not fitted"
        return f"GapNet(group={self.group!r}, n_models={self.n_models}, {state})"
