"""Figure 3 (and appendix Figure A1): DIF classification for every anchor choice.

Each panel is one grouping; rows are the anchor signal, columns the tested
signal. Colour is the largest effect size over focal groups (expected
absolute log-odds difference); the letter is the pre-specified class after
Holm correction: L = large, M = moderate, n = significant but negligible,
blank = not significant. Diagonal = anchor itself (not tested); rows struck
out = linking failed (anchor slope changes sign between groups).

Input: results/dif_{variant}.csv (03_fit_dif.py)
Output: figures/fig3_anchor_sweep_{variant}.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import GROUPING_TITLES, MUTED, SEQ_BLUE, SIGNAL_LABELS, save, setup_style

LETTER = {"large": "L", "moderate": "M", "negligible": "n", "none": ""}
ES_MAX = 2.0


def main():
    args = parse_args(__doc__, lambda ap: ap.add_argument("--variant", default="dependence"))
    ctx = setup(args)
    S = ctx["cfg"]["signals"]
    d = pd.read_csv(ctx["results"] / f"dif_{args.variant}.csv")
    tests = d.drop_duplicates(["grouping", "anchor", "signal"])
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.35), gridspec_kw={"wspace": 0.08})
    for ax, grouping in zip(axes, ctx["cfg"]["groupings"]):
        t = tests[tests.grouping == grouping]
        M = np.full((len(S), len(S)), np.nan)
        for _, r in t.iterrows():
            i, j = S.index(r.anchor), S.index(r.signal)
            M[i, j] = r.es_max if r.anchor_ok else np.nan
        im = ax.imshow(np.clip(M, 0, ES_MAX), cmap=SEQ_BLUE, vmin=0, vmax=ES_MAX)
        for _, r in t.iterrows():
            i, j = S.index(r.anchor), S.index(r.signal)
            if not r.anchor_ok:
                ax.text(j, i, "x", ha="center", va="center", fontsize=5, color=MUTED)
                continue
            txt = LETTER[r.dif_class]
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.5,
                    color="white" if r.es_max > 1.1 else "#1f1f1f", fontweight="bold")
        for k in range(len(S)):
            ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, color="#d9d9d9", lw=0))
        ax.set_xticks(range(len(S)), [SIGNAL_LABELS[s] for s in S], rotation=70, ha="right")
        ax.set_yticks(range(len(S)), [SIGNAL_LABELS[s] for s in S] if grouping == "activity" else [])
        ax.set_title(GROUPING_TITLES[grouping])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("anchor (assumed invariant)")
    axes[0].set_xlabel("tested signal")
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.015)
    cb.set_label("max effect size\n(|log-odds| diff.)", color=MUTED)
    cb.outline.set_visible(False)
    save(fig, ctx["figures"] / f"fig3_anchor_sweep_{args.variant}")


if __name__ == "__main__":
    main()
