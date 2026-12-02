"""Table 3: how many DIF tests reject under each procedure (instructor feedback item 1).

One test = (grouping, anchor, tested signal); 4 x 8 x 7 = 224 per model.
Compares the naive view-level LR test (the pre-analysis plan's original
proposal) with the cluster-bootstrap Wald test, before/after Holm, and the
pre-specified effect-size classification.

Inputs: results/dif_{variant}.csv (03), results/lr_tests.csv (04)
Output: paper/tables/tab3_dif_summary.tex
"""
import pandas as pd

from difeng.dif import holm
from difeng.pipeline import parse_args, setup
from difeng.tables import write


def main():
    ctx = setup(parse_args(__doc__))
    alpha = ctx["cfg"]["decision_rules"]["alpha"]
    lr = pd.read_csv(ctx["results"] / "lr_tests.csv")
    cols = {}
    for v in ["independent", "dependence"]:
        t = pd.read_csv(ctx["results"] / f"dif_{v}.csv").drop_duplicates(["grouping", "anchor", "signal"])
        n_ok = int(t.anchor_ok.sum())
        l = lr[lr.variant == v]
        cnt = t.dif_class.value_counts()
        cols[v] = [
            f"{n_ok}/{len(t)}",
            f"{(l.p_lr < alpha).sum()}/{len(l)}",
            f"{(holm(l.p_lr.to_numpy()) < alpha).sum()}/{len(l)}",
            f"{(t.p < alpha).sum()}/{n_ok}",
            f"{(t.p_holm < alpha).sum()}/{n_ok}",
            f"{((t.es_max >= ctx['cfg']['decision_rules']['es_large']) & t.anchor_ok).sum()}/{n_ok}",
            f"{cnt.get('large', 0)} / {cnt.get('moderate', 0)} / {cnt.get('negligible', 0)}",
        ]
    labels = ["Tests with a usable anchor (linking defined)",
              r"Naive view-level LR test, $p<.05$",
              r"Naive view-level LR test, Holm $p<.05$",
              r"Cluster-bootstrap Wald test, $p<.05$",
              r"Cluster-bootstrap Wald test, Holm $p<.05$",
              r"Effect size $\ge 0.64$ (point estimate only)",
              r"\textbf{Pre-specified rule}: large / moderate / negligible"]
    rows = [f"{lab} & {a} & {b} \\\\" for lab, a, b in zip(labels, cols["independent"], cols["dependence"])]
    body = "\n".join([r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
                      r"Procedure & Standard 2PL & Dependence 2PL \\", r"\midrule", *rows[:1], r"\midrule",
                      *rows[1:], r"\bottomrule", r"\end{tabular}"])
    write(ctx, "tab3_dif_summary", body)


if __name__ == "__main__":
    main()
