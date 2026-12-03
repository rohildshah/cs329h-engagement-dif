"""Table 4: lasso (BIC) selected anchors and flagged signals, per model and grouping.

Input: results/lasso_summary.csv (05_lasso.py)
Output: paper/tables/tab4_lasso.tex
"""
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import GROUPING_TITLES
from difeng.tables import write

ABBR = {"click": "Ck", "long_view": "LV", "like": "Lk", "follow": "Fo", "comment": "Cm", "forward": "Fw",
        "hate": "Ht", "profile": "Pr"}
RARE = {"follow", "comment", "forward"}


def fmt(cell: str) -> str:
    """Format a ';'-separated signal list as abbreviations ('--' if empty)."""
    items = [s for s in str(cell).split(";") if s]
    if not items:
        return "--"
    return " ".join(r"\textbf{" + ABBR[s] + "}" if s in RARE else ABBR[s] for s in items)


def main():
    ctx = setup(parse_args(__doc__))
    las = pd.read_csv(ctx["results"] / "lasso_summary.csv").fillna("")
    rows = []
    for grouping in ctx["cfg"]["groupings"]:
        cells = []
        for v in ["independent", "dependence"]:
            r = las[(las.variant == v) & (las.grouping == grouping)].iloc[0]
            cells += [fmt(r.anchors), fmt(r.flagged)]
        rows.append(f"{GROUPING_TITLES[grouping]} & " + " & ".join(cells) + r" \\")
    body = "\n".join([
        r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Standard 2PL} & \multicolumn{2}{c}{Dependence 2PL} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Grouping & anchors & flagged & anchors & flagged \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"])
    write(ctx, "tab4_lasso", body)


if __name__ == "__main__":
    main()
