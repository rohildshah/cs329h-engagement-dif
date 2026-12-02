"""Figure 2: pairwise local dependence under the independent vs dependence 2PL.

Each cell is log2(observed / model-implied) co-occurrence of a signal pair on
all views; 0 means the model reproduces the pair's co-occurrence.

Input: results/local_dependence_pairs.csv (06_local_dependence.py)
Output: figures/fig2_local_dependence.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import DIVERGING, MUTED, SIGNAL_LABELS, save, setup_style


def main():
    ctx = setup(parse_args(__doc__))
    S = ctx["cfg"]["signals"]
    p = pd.read_csv(ctx["results"] / "local_dependence_pairs.csv")
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), gridspec_kw={"wspace": 0.45})
    lim = 4.0
    for ax, model, title in zip(axes, ["independent", "dependence"],
                                ["Standard 2PL (local independence)", "Dependence 2PL"]):
        M = np.full((len(S), len(S)), np.nan)
        for _, r in p.iterrows():
            i, j = S.index(r.signal_2), S.index(r.signal_1)
            M[i, j] = np.log2(max(r[f"oe_ratio_{model}"], 2 ** -lim))
        im = ax.imshow(np.clip(M, -lim, lim), cmap=DIVERGING, vmin=-lim, vmax=lim)
        for i in range(len(S)):
            for j in range(i):
                r = p[(p.signal_1 == S[j]) & (p.signal_2 == S[i])].iloc[0]
                oe = r[f"oe_ratio_{model}"]
                ax.text(j, i, f"{oe:.1f}" if oe < 10 else f"{oe:.0f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(np.log2(max(oe, 1e-3))) > 2.5 else "#1f1f1f")
        ax.set_xticks(range(len(S) - 1), [SIGNAL_LABELS[s] for s in S[:-1]], rotation=60, ha="right")
        ax.set_yticks(range(1, len(S)), [SIGNAL_LABELS[s] for s in S[1:]])
        ax.set_xlim(-0.5, len(S) - 1.5)
        ax.set_ylim(len(S) - 0.5, 0.5)
        ax.set_title(title)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("log$_2$(observed / expected) co-occurrence", color=MUTED)
    cb.outline.set_visible(False)
    save(fig, ctx["figures"] / "fig2_local_dependence")


if __name__ == "__main__":
    main()
