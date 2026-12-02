"""How much does accounting for DIF change what a signal is taken to mean? (dependence model)

For each grouping, compares three ways of scoring views:
  * the no-DIF model (all signal parameters shared across groups, as a
    feed with shared weights implicitly assumes),
  * the lasso DIF model (data-selected anchors; results/lasso/),
  * the single-anchor DIF models for every anchor (anchor sensitivity).
For each, we compute the "value of a signal" per group: the average increase
in a view's posterior mean value E[V | signals] when that signal is switched
on, all else equal. We also compare per-view EAP scores between the no-DIF
and lasso models.

Requires: results/fits/dependence_*_point.npz (03) and results/lasso/dependence_*.npz (05).
Outputs
  results/value_shift.csv
  results/eap_shift.csv
"""
import numpy as np
import pandas as pd

from difeng.dif import unpack_per_group
from difeng.model import FitResult, fit_model, link, posterior, signal_value
from difeng.pipeline import get_views, grouping_data, parse_args, setup

VARIANT = "dependence"


def load_npz(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the earlier pipeline steps first (see Makefile).")
    return dict(np.load(path, allow_pickle=True))


def main():
    ctx = setup(parse_args(__doc__))
    cfg = ctx["cfg"]
    S = cfg["signals"]
    views = get_views(ctx)
    vrows, erows = [], []
    for grouping in cfg["groupings"]:
        pd_ = grouping_data(ctx, views, grouping, with_users=False)
        labels = pd_.group_labels
        models = {"no_dif": fit_model(pd_, S, cfg["watch_signals"], free=[], n_quad=ctx["n_quad"])}
        las = load_npz(ctx["results"] / "lasso" / f"{VARIANT}_{grouping}.npz")
        models["lasso"] = FitResult(las["a"], las["b"], las["c"], las["mu"], las["sigma"], np.nan, 0)
        point = load_npz(ctx["results"] / "fits" / f"{VARIANT}_{grouping}_point.npz")
        per_group = unpack_per_group(point)
        for A, s in enumerate(S):
            r = link(per_group, A)
            if np.all(r.sigma > 0):
                models[f"anchor:{s}"] = r
        for mname, res in models.items():
            for k, s in enumerate(S):
                val = signal_value(res, pd_.Y, pd_.group, pd_.counts, k)
                for g, lab in enumerate(labels):
                    vrows.append({"grouping": grouping, "model": mname, "signal": s, "group": lab,
                                  "value": val[g], "ratio_to_ref": val[g] / val[0]})
        e0, _ = posterior(models["no_dif"], pd_.Y, pd_.group)
        e1, _ = posterior(models["lasso"], pd_.Y, pd_.group)
        w = pd_.counts
        top0 = e0 >= np.quantile(np.repeat(e0, w.astype(int)), 0.9)
        top1 = e1 >= np.quantile(np.repeat(e1, w.astype(int)), 0.9)
        for g, lab in enumerate(labels):
            m = pd_.group == g
            erows.append({"grouping": grouping, "group": lab,
                          "mean_eap_no_dif": np.average(e0[m], weights=w[m]),
                          "mean_eap_lasso": np.average(e1[m], weights=w[m]),
                          "share_top10_no_dif": w[m & top0].sum() / w[m].sum(),
                          "share_top10_lasso": w[m & top1].sum() / w[m].sum()})
        c = np.cov(e0, e1, aweights=w)
        erows.append({"grouping": grouping, "group": "ALL", "corr_eap": c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])})
    pd.DataFrame(vrows).to_csv(ctx["results"] / "value_shift.csv", index=False)
    pd.DataFrame(erows).to_csv(ctx["results"] / "eap_shift.csv", index=False)
    v = pd.DataFrame(vrows)
    print(v[v.model.isin(["no_dif", "lasso"])].pivot_table(index=["grouping", "signal"], columns=["model", "group"],
                                                         values="value").round(2).to_string())


if __name__ == "__main__":
    main()
