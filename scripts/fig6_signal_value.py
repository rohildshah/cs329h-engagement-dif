"""Figure 6: how much value each signal is taken to indicate, per group.

y = average increase in a view's posterior mean value E[V | signals] when the
signal is switched on (all else equal). Hollow markers: no-DIF model (shared
signal parameters, as shared feed weights assume). Filled markers: lasso DIF
model. Dependence 2PL.

Input: results/value_shift.csv (07_value_shift.py)
Output: figures/fig6_signal_value.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import AXIS, GROUP_COLORS, GROUPING_TITLES, SIGNAL_LABELS, save, setup_style

SHOW = ["long_view", "like", "follow", "comment", "forward", "profile", "hate"]


def main():
    ctx = setup(parse_args(__doc__))
    v = pd.read_csv(ctx["results"] / "value_shift.csv")
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=True, gridspec_kw={"wspace": 0.08})
    x = np.arange(len(SHOW))
    for ax, grouping in zip(axes, ctx["cfg"]["groupings"]):
        sub = v[v.grouping == grouping]
        groups = list(dict.fromkeys(sub.group))
        for gi, g in enumerate(groups):
            off = (gi - (len(groups) - 1) / 2) * 0.22
            for model, filled in [("no_dif", False), ("lasso", True)]:
                s = sub[(sub.model == model) & (sub.group == g)].set_index("signal").reindex(SHOW)
                ax.scatter(x + off, s.value, s=13, marker="o", linewidth=0.9, zorder=3,
                           facecolor=GROUP_COLORS[gi] if filled else "white", edgecolor=GROUP_COLORS[gi],
                           label=g.replace("_", "-") if filled else None)
        ax.axhline(0, color=AXIS, lw=0.6)
        ax.set_xticks(x, [SIGNAL_LABELS[s] for s in SHOW], rotation=60, ha="right")
        ax.set_title(GROUPING_TITLES[grouping])
        ax.legend(loc="upper right", handletextpad=0.1, borderaxespad=0.1, fontsize=6)
        ax.set_ylim(-0.2, 4.6)
        ax.grid(axis="y")
    axes[0].set_ylabel(r"$\Delta\,\mathbb{E}[V\mid\mathbf{Y}]$ when signal fires")
    save(fig, ctx["figures"] / "fig6_signal_value")


if __name__ == "__main__":
    main()
