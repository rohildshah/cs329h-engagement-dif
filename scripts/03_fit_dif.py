"""Anchor sweep with cluster-bootstrap Wald DIF tests (main DIF results).

For each model variant (independent 2PL, dependence 2PL) and each grouping:
  1. fit a separate model per group (= the single-anchor "free baseline"),
  2. cluster-bootstrap those fits over users (stratified by group),
  3. link the groups through every possible anchor signal and test every other
     signal for DIF (omnibus Wald test, bootstrap covariance), with effect sizes,
  4. apply the pre-specified Holm correction and ES thresholds (config.yaml).

Outputs
  results/fits/{variant}_{grouping}_{point,boot}.npz
  results/dif_{variant}.csv    one row per variant x grouping x anchor x signal x focal group
"""
import time

import numpy as np
import pandas as pd

from difeng.dif import (VARIANTS, anchor_sweep_table, finalize_classification, pack_per_group,
                        run_bootstrap, watch_for)
from difeng.model import fit_per_group
from difeng.pipeline import child_seed, get_views, grouping_data, parse_args, setup


def main():
    args = parse_args(__doc__, lambda ap: ap.add_argument("--variants", nargs="+", default=list(VARIANTS)))
    ctx = setup(args)
    cfg = ctx["cfg"]
    signals = cfg["signals"]
    views = get_views(ctx)
    fits_dir = ctx["results"] / "fits"
    fits_dir.mkdir(exist_ok=True)
    for variant in args.variants:
        watch = watch_for(variant, cfg)
        watch_idx = [signals.index(s) for s in (watch or [])]
        tables = []
        for grouping in cfg["groupings"]:
            t0 = time.time()
            pd_ = grouping_data(ctx, views, grouping)
            per_group = fit_per_group(pd_, signals, watch, ctx["n_quad"])
            point = pack_per_group(per_group)
            boot = run_bootstrap(pd_, signals, watch, ctx["n_boot"], child_seed(cfg, "boot", variant, grouping),
                                 warm=per_group, n_quad=ctx["n_quad"])
            np.savez(fits_dir / f"{variant}_{grouping}_point.npz", **point, groups=pd_.group_labels)
            np.savez(fits_dir / f"{variant}_{grouping}_boot.npz", **boot)
            tab = anchor_sweep_table(point, boot, signals, watch_idx, pd_.group_labels, cfg["decision_rules"])
            tab.insert(0, "grouping", grouping)
            tab.insert(0, "variant", variant)
            tables.append(tab)
            print(f"[{variant}] {grouping}: {ctx['n_boot']} bootstrap replicates in {time.time() - t0:.0f}s")
        table = finalize_classification(pd.concat(tables, ignore_index=True), cfg["decision_rules"])
        table.to_csv(ctx["results"] / f"dif_{variant}.csv", index=False)
        tests = table.drop_duplicates(["grouping", "anchor", "signal"])
        print(f"[{variant}] DIF classes over {len(tests)} tests:")
        print(tests["dif_class"].value_counts().to_string())


if __name__ == "__main__":
    main()
