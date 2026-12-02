"""Figure 4: estimated latent-value mean of each focal group under every anchor.

Points are mu_g (reference group fixed at 0) with 95% cluster-bootstrap
intervals; dashed lines mark the lasso (data-selected anchor) estimate.
If anchors agreed, all points in a panel would line up at one height.

Inputs: results/dif_dependence.csv (03), results/lasso/dependence_*.npz (05, optional)
Output: figures/fig4_group_means.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import AXIS, GROUP_COLORS, GROUPING_TITLES, SIGNAL_LABELS, save, setup_style

VARIANT = "dependence"


def main():
    ctx = setup(parse_args(__doc__))
    S = ctx["cfg"]["signals"]
    d = pd.read_csv(ctx["results"] / f"dif_{VARIANT}.csv")
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.3})
    for ax, grouping in zip(axes, ctx["cfg"]["groupings"]):
        t = d[d.grouping == grouping].drop_duplicates(["anchor", "focal"])
        focals = list(dict.fromkeys(t.focal))
        lasso_path = ctx["results"] / "lasso" / f"{VARIANT}_{grouping}.npz"
        las = np.load(lasso_path, allow_pickle=True) if lasso_path.exists() else None
        for fi, focal in enumerate(focals):
            col = GROUP_COLORS[fi + 1]
            sub = t[(t.focal == focal) & t.anchor_ok].set_index("anchor").reindex(S)
            x = np.arange(len(S)) + (fi - (len(focals) - 1) / 2) * 0.22
            ax.errorbar(x, sub.mu_focal, yerr=[sub.mu_focal - sub.mu_lo, sub.mu_hi - sub.mu_focal], fmt="o",
                        ms=3, color=col, elinewidth=0.8, capsize=0, label=f"{focal}".replace("_", "-"))
            if las is not None:
                ax.axhline(las["mu"][fi + 1], color=col, lw=0.8, ls="--")
        ax.axhline(0, color=AXIS, lw=0.6)
        ref = t.reference.iloc[0]
        ax.set_title(f"{GROUPING_TITLES[grouping]}\n(vs. {ref})".replace("_", "-"))
        ax.set_xticks(range(len(S)), [SIGNAL_LABELS[s] for s in S], rotation=70, ha="right")
        lo, hi = np.nanpercentile(t.mu_focal[t.anchor_ok], [0, 100])
        pad = max(0.3, 0.15 * (hi - lo))
        ax.set_ylim(max(lo - pad, -3), min(hi + pad, 3))
        ax.legend(loc="best", handletextpad=0.1, borderaxespad=0.2, frameon=True, framealpha=0.92,
                  edgecolor="none", fontsize=6)
    axes[0].set_ylabel(r"group mean $\hat\mu_g$ of value $V$")
    fig.text(0.5, -0.2, "anchor signal", ha="center")
    save(fig, ctx["figures"] / "fig4_group_means")


if __name__ == "__main__":
    main()
