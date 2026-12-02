"""Matplotlib plots for GapNet."""

from __future__ import annotations


def plot_effects(model, feature, ax=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install 'gapnet[plot]'") from exc
    df = model.effects(feature)
    name = df.attrs.get("feature", feature)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    binary = df["value"].nunique() <= 2
    groups = list(dict.fromkeys(df["group"]))
    for i, g in enumerate(groups):
        d = df[df["group"] == g]
        if binary:
            row = d[d["value"] == d["value"].max()].iloc[0]
            ax.errorbar([i], [row.effect], yerr=[[row.effect - row.lower], [row.upper - row.effect]],
                        fmt="o", capsize=4, label=str(g))
        else:
            line, = ax.plot(d["value"], d["effect"], lw=2, label=str(g))
            ax.fill_between(d["value"], d["lower"], d["upper"], color=line.get_color(), alpha=0.15, lw=0)
    if binary:
        ax.set_xticks(range(len(groups)), [str(g) for g in groups])
        ax.axhline(0, color="0.6", lw=1)
    unit = "log-odds" if model.task_ == "binary" else "outcome"
    ax.set_xlabel(name if not binary else model.group)
    ax.set_ylabel(f"effect on {unit}")
    ax.set_title(f"Effect of {name} by {model.group}")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
