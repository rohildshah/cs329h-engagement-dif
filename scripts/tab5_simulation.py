"""Table 5: simulation study (known DIF, user-clustered views).

Rejection rates of the naive LR test vs. the cluster-bootstrap Wald test,
the pre-specified 'large DIF' flag, and lasso anchor recovery.

Inputs: results/simulation.csv, results/simulation_lasso.csv (02_simulation.py)
Output: paper/tables/tab5_simulation.tex
"""
import pandas as pd

from difeng.pipeline import parse_args, setup
from difeng.tables import write


def main():
    ctx = setup(parse_args(__doc__))
    # keep_default_na=False: pandas would otherwise parse the scenario name "null" as NaN
    s = pd.read_csv(ctx["results"] / "simulation.csv", keep_default_na=False, na_values=[""])
    las = pd.read_csv(ctx["results"] / "simulation_lasso.csv", keep_default_na=False)
    a = ctx["cfg"]["decision_rules"]["alpha"]
    rows = []
    for (sc, td), g in s.groupby(["scenario", "true_dif"], sort=False):
        what = "DIF signals (like, profile)" if td else ("all 7 signals" if sc == "null" else "DIF-free signals")
        g = g[g.anchor_ok]
        rows.append(f"{sc} & {what} & {len(g)} & {(g.p_lr < a).mean():.2f} & {(g.p < a).mean():.2f} & "
                    f"{g.flag.mean():.2f} \\\\")
    body = "\n".join([r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
                      r"Scenario & Signals & Tests & Naive LR $p<.05$ & Cluster Wald $p<.05$ & Large-DIF flag \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])
    write(ctx, "tab5_simulation", body)
    for sc, g in las.groupby("scenario"):
        print(sc, "lasso flagged:", g.flagged.value_counts().to_dict())
        print(sc, "mu1/sigma1 mean:", g.mu1.mean().round(3), g.sigma1.mean().round(3))
    m = s.groupby(["scenario", "signal"]).agg(dA=("delta_a", "mean"), dB=("delta_b", "mean"),
                                               mu=("mu_focal", "mean"), sig=("sigma_focal", "mean"))
    print(m.round(2))


if __name__ == "__main__":
    main()
