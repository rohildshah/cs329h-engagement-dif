"""Simulation study: does the pipeline recover known DIF under user clustering?

Two scenarios with two groups, the dependence 2PL as the true model and views
nested in users (30% of Var(V) shared within user):
  * null: no DIF in any signal;
  * dif:  like has uniform DIF (Delta b = +0.8) and profile has non-uniform
          DIF (Delta a = +0.8) in the focal group.
Group 1 also has a different latent distribution (mu = 0.3, sigma = 1.2), which
a correct analysis must not mistake for DIF.

For each replicate we run exactly the real-data pipeline with comment as the
(true) anchor: per-group fits, user cluster bootstrap, Wald tests, effect
sizes, Holm correction across the replicate's tests, plus the naive view-level
LR test and the lasso anchor selection.

Output: results/simulation.csv (one row per scenario x replicate x signal)
        results/simulation_lasso.csv
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from difeng.data import compress
from difeng.dif import _boot_worker, anchor_sweep_table, holm, lr_tests, pack_per_group
from difeng.lasso import lasso_path
from difeng.model import dependence_matrix, fit_per_group
from difeng.pipeline import child_seed, parse_args, setup
from difeng.simulate import default_truth, simulate_views

SCENARIOS = {"null": {}, "dif": {"like": (0.0, 0.8), "profile": (0.8, 0.0)}}
USERS_PER_GROUP = 3000
VIEWS_PER_USER = 30
USER_SHARE = 0.3
ANCHOR = "comment"  # true DIF-free, non-watch anchor (watch slopes are weakly identified)


def one_rep(arg):
    """Simulate, fit, bootstrap and lasso one (scenario, replicate) pair (runs in a subprocess)."""
    import torch
    torch.set_num_threads(1)
    cfg, scenario, rep, n_boot, n_quad = arg
    S, watch = cfg["signals"], cfg["watch_signals"]
    truth = default_truth(S, dependence_matrix(S, watch), SCENARIOS[scenario])
    rng = np.random.default_rng(child_seed(cfg, "sim", scenario, str(rep)))
    views = simulate_views(truth, USERS_PER_GROUP, VIEWS_PER_USER, USER_SHARE, rng, S)
    pd_ = compress(views, S, "group", ["0", "1"])
    per_group = fit_per_group(pd_, S, watch, n_quad)
    seeds = [int(s.generate_state(1)[0]) for s in child_seed(cfg, "simboot", scenario, str(rep)).spawn(n_boot)]
    boot_list = _boot_worker((pd_, S, watch, seeds, per_group, n_quad))
    boot = {k: np.stack([b[k] for b in boot_list]) for k in boot_list[0]}
    tab = anchor_sweep_table(pack_per_group(per_group), boot, S, [S.index(w) for w in watch],
                             pd_.group_labels, cfg["decision_rules"])
    tab = tab[tab.anchor == ANCHOR].copy()
    lr = lr_tests(pd_, per_group, S, watch, [ANCHOR], n_quad)
    if lr.empty:  # anchor slope changed sign in this replicate: linking (and the LR test) undefined
        tab["p_lr"] = np.nan
    else:
        tab = tab.merge(lr[["signal", "p_lr"]], on="signal", how="left")
    tab["p_holm"] = holm(tab["p"].fillna(1.0).to_numpy())
    rules = cfg["decision_rules"]
    tab["flag"] = (tab.p_holm < rules["alpha"]) & (tab.es >= rules["es_large"])
    tab["true_delta_a"] = [truth.a[1, S.index(s)] - truth.a[0, S.index(s)] for s in tab.signal]
    tab["true_delta_b"] = [truth.b[1, S.index(s)] - truth.b[0, S.index(s)] for s in tab.signal]
    tab["true_dif"] = (tab.true_delta_a != 0) | (tab.true_delta_b != 0)
    tab["scenario"], tab["rep"] = scenario, rep
    las = lasso_path(pd_, S, watch, n_lambda=15, ratio=1e-2, n_quad=n_quad)
    lrow = {"scenario": scenario, "rep": rep, "anchors": ";".join(las["anchors"]),
            "flagged": ";".join(las["flagged"]), "mu1": las["result"].mu[1], "sigma1": las["result"].sigma[1]}
    return tab, lrow


def main():
    ctx = setup(parse_args(__doc__))
    n_rep = 3 if ctx["quick"] else 12
    n_boot = 20 if ctx["quick"] else 100
    jobs = [(ctx["cfg"], sc, r, n_boot, ctx["n_quad"]) for sc in SCENARIOS for r in range(n_rep)]
    with ProcessPoolExecutor(8) as ex:
        out = list(ex.map(one_rep, jobs))
    tab = pd.concat([o[0] for o in out], ignore_index=True)
    tab.to_csv(ctx["results"] / "simulation.csv", index=False)
    pd.DataFrame([o[1] for o in out]).to_csv(ctx["results"] / "simulation_lasso.csv", index=False)
    summ = tab.groupby(["scenario", "true_dif"]).agg(
        wald_reject=("p", lambda p: (p < 0.05).mean()), lr_reject=("p_lr", lambda p: (p < 0.05).mean()),
        flagged=("flag", "mean"), n=("p", "size"))
    print(summ.to_string())


if __name__ == "__main__":
    main()
