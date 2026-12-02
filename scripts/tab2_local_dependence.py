"""Table 2: local dependence: standard 2PL vs. dependence 2PL on all views.

Input: results/local_dependence_summary.json, results/local_dependence_pairs.csv (06)
Output: paper/tables/tab2_local_dependence.tex
"""
import json

import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.tables import write


def main():
    ctx = setup(parse_args(__doc__))
    s = json.load(open(ctx["results"] / "local_dependence_summary.json"))
    pairs = pd.read_csv(ctx["results"] / "local_dependence_pairs.csv")
    rows = []
    for name, label in [("independent", "Standard 2PL"), ("dependence", "Dependence 2PL")]:
        m = s[name]
        worst = pairs.loc[pairs[f"g2_{name}"].idxmax()]
        rows.append(f"{label} & {m['n_params']} & {m['loglik']:,.0f} & {m['bic']:,.0f} & "
                    f"{m['n_pairs_g2_significant']}/{len(pairs)} & {m['max_abs_q3']:.2f} & "
                    f"{worst.signal_1.replace('_', ' ')}--{worst.signal_2.replace('_', ' ')} "
                    f"({worst[f'oe_ratio_{name}']:.1f}) \\\\")
    body = "\n".join([
        r"\begin{tabular}{@{}lrrrrrl@{}}", r"\toprule",
        r"Model & Params & Log-lik. & BIC & LD pairs & max $|Q_3|$ & worst pair (O/E) \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"])
    write(ctx, "tab2_local_dependence", body)
    print(f"LR = {s['lr_dependence']:.1f}, df = {s['df']}")


if __name__ == "__main__":
    main()
