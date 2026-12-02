"""Table 1: groups, sizes and engagement rates (per 1,000 views).

Input: results/descriptives.csv (01_prepare_data.py)
Output: paper/tables/tab1_data.tex
"""
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.plotting import GROUPING_TITLES
from difeng.tables import esc, write


def main():
    ctx = setup(parse_args(__doc__))
    S = ctx["cfg"]["signals"]
    d = pd.read_csv(ctx["results"] / "descriptives.csv")
    head = " & ".join(["Group", "Users", "Views"] + [s.replace("_", " ") for s in S])
    lines = [r"\begin{tabular}{@{}ll rr " + "r" * len(S) + "@{}}", r"\toprule",
             r" & " + head + r" \\", r"\midrule"]
    for _, r in d.iterrows():
        title = "All views" if r.grouping == "all" else GROUPING_TITLES[r.grouping]
        if r.grouping == "all":
            name = ""
        else:
            name = esc(r.group).replace("non\\_creator", "non-creator")
        rates = " & ".join(f"{1000 * r[s]:.2f}" if r[s] < 0.01 else f"{1000 * r[s]:.0f}" for s in S)
        first = r.grouping == "all" or r.group == d[d.grouping == r.grouping].group.iloc[0]
        lines.append(f"{title if first else ''} & {name} & "
                     f"{int(r.users):,} & {int(r.views):,} & {rates} \\\\")
        if r.grouping == "all":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(ctx, "tab1_data", "\n".join(lines))


if __name__ == "__main__":
    main()
