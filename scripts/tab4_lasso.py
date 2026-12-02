"""Table 4: lasso-selected anchors vs. the anchor sweep.

For each model and grouping: the BIC-selected anchors and flagged signals, and
whether each flagged signal is also flagged (large DIF) in the sweep under
any usable anchor.

Inputs: results/lasso_summary.csv (05), results/dif_{variant}.csv (03)
Output: paper/tables/tab4_lasso.tex
"""
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import GROUPING_TITLES
from difeng.tables import write


def fmt(lst):
    return ", ".join(s.replace("_", " ") for s in lst) if lst else "--"


def main():
    ctx = setup(parse_args(__doc__))
    las = pd.read_csv(ctx["results"] / "lasso_summary.csv").fillna("")
    rows = []
    for v, label in [("independent", "Standard"), ("dependence", "Dependence")]:
        t = pd.read_csv(ctx["results"] / f"dif_{v}.csv").drop_duplicates(["grouping", "anchor", "signal"])
        for grouping in ctx["cfg"]["groupings"]:
            r = las[(las.variant == v) & (las.grouping == grouping)].iloc[0]
            anchors = [s for s in str(r.anchors).split(";") if s]
            flagged = [s for s in str(r.flagged).split(";") if s]
            sweep = t[(t.grouping == grouping) & (t.dif_class == "large")]
            in_sweep = sorted(set(sweep.signal) | set(sweep.anchor))
            rows.append(f"{label if grouping == 'activity' else ''} & {GROUPING_TITLES[grouping]} & "
                        f"{fmt(anchors)} & {fmt(flagged)} & {fmt(in_sweep)} \\\\")
        rows.append(r"\midrule")
    body = "\n".join([r"\begin{tabular}{@{}llp{3.3cm}p{3.3cm}p{3.3cm}@{}}", r"\toprule",
                      r"Model & Grouping & Lasso anchors & Lasso flagged & Signals in a large-DIF pair (sweep) \\",
                      r"\midrule", *rows[:-1], r"\bottomrule", r"\end{tabular}"])
    write(ctx, "tab4_lasso", body)


if __name__ == "__main__":
    main()
