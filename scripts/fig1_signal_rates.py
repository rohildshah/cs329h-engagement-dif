"""Figure 1: base rate of each engagement signal by user group (log scale).

Input: results/descriptives.csv (01_prepare_data.py)
Output: figures/fig1_signal_rates.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import GROUP_COLORS, GROUPING_TITLES, SIGNAL_LABELS, save, setup_style


def main():
    ctx = setup(parse_args(__doc__))
    cfg = ctx["cfg"]
    d = pd.read_csv(ctx["results"] / "descriptives.csv")
    S = cfg["signals"]
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(S))
    for ax, grouping in zip(axes, cfg["groupings"]):
        sub = d[d.grouping == grouping]
        for i, (_, row) in enumerate(sub.iterrows()):
            ax.scatter(row[S].to_numpy(float), y + (i - 1) * 0.18, s=12, color=GROUP_COLORS[i],
                       edgecolor="white", linewidth=0.5, label=str(row["group"]).replace("_", "-"), zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(5e-5, 0.4)
        ax.set_title(GROUPING_TITLES[grouping])
        ax.grid(axis="x", which="major")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, handletextpad=0.0, columnspacing=0.3,
                  handlelength=1.0, fontsize=6.3)
        ax.set_xlabel("share of views")
    axes[0].set_yticks(y, [SIGNAL_LABELS[s] for s in S])
    axes[0].invert_yaxis()
    save(fig, ctx["figures"] / "fig1_signal_rates")


if __name__ == "__main__":
    main()
