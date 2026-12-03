"""Data-driven anchor selection with lasso-regularised DIF (Belzak & Bauer, 2020).

Outputs
  results/lasso/{variant}_{grouping}.npz   lambda path, BIC, per-signal deviation norms
  results/lasso_summary.csv                 selected anchors / flagged signals per variant x grouping
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from difeng.dif import VARIANTS, watch_for
from difeng.lasso import lasso_path
from difeng.pipeline import get_views, grouping_data, parse_args, setup

N_LAMBDA = 20
RATIO = 1e-2


def job(arg):
    """Fit the lasso path for one (variant, grouping) pair (runs in a subprocess)."""
    import torch
    torch.set_num_threads(1)
    ctx, variant, grouping = arg
    cfg = ctx["cfg"]
    pd_ = grouping_data(ctx, get_views(ctx), grouping, with_users=False)
    out = lasso_path(pd_, cfg["signals"], watch_for(variant, cfg), n_lambda=N_LAMBDA, ratio=RATIO,
                     n_quad=ctx["n_quad"])
    res = out["result"]
    np.savez(ctx["results"] / "lasso" / f"{variant}_{grouping}.npz", **{
        "lambda": out["lambda"], "bic": np.array(out["bic"]), "loglik": np.array(out["loglik"]),
        "n_nonzero": np.array(out["n_nonzero"]), "dev_norm": out["dev_norm"], "best": out["best"],
        "a": res.a, "b": res.b, "c": res.c, "mu": res.mu, "sigma": res.sigma, "groups": pd_.group_labels})
    return {"variant": variant, "grouping": grouping, "selected_lambda": out["selected_lambda"],
            "anchors": ";".join(out["anchors"]), "flagged": ";".join(out["flagged"]),
            "mu": ";".join(f"{m:.3f}" for m in res.mu[1:]), "sigma": ";".join(f"{s:.3f}" for s in res.sigma[1:])}


def main():
    ctx = setup(parse_args(__doc__))
    (ctx["results"] / "lasso").mkdir(exist_ok=True)
    jobs = [(ctx, v, g) for v in VARIANTS for g in ctx["cfg"]["groupings"]]
    with ProcessPoolExecutor(min(len(jobs), 8)) as ex:
        rows = list(ex.map(job, jobs))
    out = pd.DataFrame(rows)
    out.to_csv(ctx["results"] / "lasso_summary.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
