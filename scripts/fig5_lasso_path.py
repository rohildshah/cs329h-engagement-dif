"""Figure 5: lasso regularisation paths for data-driven anchor selection (dependence model).

Each line is one signal's total group deviation (L1 norm of Delta a, Delta b,
Delta c over focal groups) as the penalty lambda decreases; the dashed line is
the BIC-selected lambda. Signals still at zero there are the selected anchors.

Input: results/lasso/dependence_*.npz (05_lasso.py)
Output: figures/fig5_lasso_path.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np

from difeng.pipeline import parse_args, setup
from difeng.plotting import GROUPING_TITLES, MUTED, SIGNAL_LABELS, save, setup_style

# Eight validated categorical slots in fixed order (one per signal, same in every panel).
SIGNAL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
VARIANT = "dependence"


def main():
    ctx = setup(parse_args(__doc__))
    S = ctx["cfg"]["signals"]
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), gridspec_kw={"wspace": 0.3})
    for ax, grouping in zip(axes, ctx["cfg"]["groupings"]):
        z = np.load(ctx["results"] / "lasso" / f"{VARIANT}_{grouping}.npz", allow_pickle=True)
        lam, dev, best = z["lambda"], z["dev_norm"], int(z["best"])
        for k, s in enumerate(S):
            ax.plot(lam, dev[:, k], color=SIGNAL_COLORS[k], lw=1.2, label=SIGNAL_LABELS[s])
        ax.axvline(lam[best], color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(GROUPING_TITLES[grouping])
        ax.set_xlabel(r"penalty $\lambda$")
        anchors = [SIGNAL_LABELS[s] for s, v in zip(S, dev[best]) if v == 0]
        ax.text(0.03, 0.97, "anchors: " + (", ".join(anchors) if anchors else "none"), transform=ax.transAxes,
                va="top", fontsize=5.5, color=MUTED, wrap=True)
    axes[0].set_ylabel("total group deviation")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.2)
    save(fig, ctx["figures"] / "fig5_lasso_path")


if __name__ == "__main__":
    main()
