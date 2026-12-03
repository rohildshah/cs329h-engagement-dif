"""Naive view-level likelihood-ratio DIF tests (comparison to the bootstrap Wald tests).

Treats all ~1.2M views as independent, as the pre-analysis plan originally
proposed. Used to show how over-powered that test is relative to the cluster bootstrap.

Output: results/lr_tests.csv
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from difeng.dif import VARIANTS, lr_tests, watch_for
from difeng.model import fit_per_group
from difeng.pipeline import get_views, grouping_data, parse_args, setup


def job(arg):
    """Run the naive LR tests for one (variant, grouping) pair (runs in a subprocess)."""
    import torch
    torch.set_num_threads(1)
    ctx, variant, grouping = arg
    cfg = ctx["cfg"]
    views = get_views(ctx)
    pd_ = grouping_data(ctx, views, grouping, with_users=False)
    watch = watch_for(variant, cfg)
    per_group = fit_per_group(pd_, cfg["signals"], watch, ctx["n_quad"])
    tab = lr_tests(pd_, per_group, cfg["signals"], watch, cfg["signals"], ctx["n_quad"])
    tab.insert(0, "grouping", grouping)
    tab.insert(0, "variant", variant)
    return tab


def main():
    ctx = setup(parse_args(__doc__))
    jobs = [(ctx, v, g) for v in VARIANTS for g in ctx["cfg"]["groupings"]]
    with ProcessPoolExecutor(min(len(jobs), 8)) as ex:
        out = pd.concat(list(ex.map(job, jobs)), ignore_index=True)
    out.to_csv(ctx["results"] / "lr_tests.csv", index=False)
    print(out.groupby("variant")["p_lr"].apply(lambda p: (p < 0.05).mean()).rename("share p<.05"))


if __name__ == "__main__":
    main()
