"""gapnet on real data: do the same things predict passing at two different schools?

Data: UCI Student Performance (Portuguese course, 649 students, CC BY 4.0), see data/README.md.
The two schools differ: 53% of Mousinho da Silveira (MS) students live in rural areas, against
18% at Gabriel Pereira (GP), and 70% of MS students pass against 92% at GP.

Question: is MS behind because its students differ (fewer study hours, more past failures, ...),
or because the same student does worse there? And do the factors matter differently at each school?

Run:  KERAS_BACKEND=jax python examples/student_performance.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gapnet import GapNet

HERE = Path(__file__).parent
FEATURES = [
    "failures",
    "higher",
    "studytime",
    "absences",
    "Medu",
    "Fedu",
    "traveltime",
    "internet",
    "schoolsup",
    "goout",
    "age",
    "female",
]


def load() -> pd.DataFrame:
    raw = pd.read_csv(HERE / "data" / "student-por.csv", sep=";")
    df = raw[
        [
            "school",
            "failures",
            "higher",
            "studytime",
            "absences",
            "Medu",
            "Fedu",
            "traveltime",
            "internet",
            "schoolsup",
            "goout",
            "age",
        ]
    ].copy()
    for col in ["higher", "internet", "schoolsup"]:
        df[col] = (df[col] == "yes").astype(int)
    df["female"] = (raw["sex"] == "F").astype(int)
    df["passed"] = (raw["G3"] >= 10).astype(int)  # 10 out of 20 is a pass in Portugal
    return df


def main():
    df = load()
    print(df.groupby("school").agg(students=("passed", "size"), pass_rate=("passed", "mean")).round(3))

    model = GapNet(group="school", random_state=0).fit(df, target="passed")
    print()
    print(model.summary())

    gaps = model.gaps(show="all")
    ms = gaps[gaps.group == "MS"].copy()
    ms["label"] = ms.feature.replace({"(baseline)": "baseline (same student)"})
    ms = ms.sort_values("gap")
    ms.round(3).to_csv(HERE / "student_performance_gaps.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(ms))
    colors = np.where(ms.significant, "#b42318", "#64748b")
    ax.hlines(y, ms.gap_lower, ms.gap_upper, colors=colors, lw=2)
    ax.scatter(ms.gap, y, c=colors, zorder=3)
    ax.axvline(0, color="#0f172a", lw=1)
    ax.set_yticks(y, ms.label)
    ax.set_xlabel("MS minus overall, log-odds of passing (95% interval)")
    ax.set_title("Same factors matter at both schools; the gap is in the baseline", fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = HERE.parent / "docs" / "student_school_gaps.png"
    fig.savefig(out, dpi=100)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
