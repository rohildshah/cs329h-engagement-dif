"""Build the view-level table and descriptive statistics (Table 1, Figure 1 inputs).

Outputs
  data/processed/views.parquet       one row per random-exposure view (tab 1)
  results/descriptives.csv           users, views and signal rates per group
"""
import pandas as pd

from difeng.data import load_views
from difeng.pipeline import get_views, parse_args, setup


def main():
    ctx = setup(parse_args(__doc__))
    cfg = ctx["cfg"]
    load_views(cfg)  # builds and caches the processed table if missing
    views = get_views(ctx)
    rows = []
    for grouping, spec in cfg["groupings"].items():
        for label in spec["bins"]:
            sub = views[views[grouping] == label]
            row = {"grouping": grouping, "group": label, "users": sub["user_id"].nunique(), "views": len(sub)}
            row.update({s: sub[s].mean() for s in cfg["signals"]})
            rows.append(row)
    overall = {"grouping": "all", "group": "all", "users": views["user_id"].nunique(), "views": len(views)}
    overall.update({s: views[s].mean() for s in cfg["signals"]})
    overall.update({f"n_{s}": int(views[s].sum()) for s in cfg["signals"]})
    out = pd.DataFrame([overall] + rows)
    out.to_csv(ctx["results"] / "descriptives.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
