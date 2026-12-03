"""Shared helpers for the scripts: paths, quick mode, seeding and data preparation per grouping."""
from __future__ import annotations

import argparse
import json
import random
import zlib
from pathlib import Path

import numpy as np
import torch

from .data import PROJECT_ROOT, compress, load_config, load_views, subsample_users

QUICK_USER_FRAC = 0.15


def parse_args(description: str, extra=None) -> argparse.Namespace:
    """Standard CLI: ``--quick`` runs a small version writing to results/quick and figures/quick."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--quick", action="store_true",
                    help="small-scale run on a 15%% user subsample with few bootstrap replicates")
    ap.add_argument("--config", default=None, help="path to config.yaml (default: repo root)")
    if extra:
        extra(ap)
    return ap.parse_args()


def setup(args) -> dict:
    """Load config, seed every RNG and return a context dict used by all scripts."""
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    sub = "quick" if args.quick else ""
    ctx = {
        "cfg": cfg,
        "quick": args.quick,
        "results": PROJECT_ROOT / "results" / sub,
        "figures": PROJECT_ROOT / "figures" / sub,
        "n_boot": cfg["bootstrap"]["n_boot_quick" if args.quick else "n_boot"],
        "n_quad": cfg["model"]["quadrature_nodes"],
    }
    ctx["results"].mkdir(parents=True, exist_ok=True)
    ctx["figures"].mkdir(parents=True, exist_ok=True)
    return ctx


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_views(ctx: dict):
    """Full view table, or the quickstart user subsample."""
    views = load_views(ctx["cfg"])
    if ctx["quick"]:
        views = subsample_users(views, QUICK_USER_FRAC, ctx["cfg"]["seed"])
    return views


def grouping_data(ctx: dict, views, grouping: str, with_users=True):
    """Compressed pattern data for one grouping (reference group first)."""
    cfg = ctx["cfg"]
    order = list(cfg["groupings"][grouping]["bins"])
    return compress(views, cfg["signals"], grouping, order, with_users=with_users)


def child_seed(cfg: dict, *keys: str) -> np.random.SeedSequence:
    """Deterministic SeedSequence for a named sub-analysis (e.g. ('boot', variant, grouping))."""
    # crc32 gives a stable integer per name (Python's hash() is salted per process),
    # so each analysis gets the same independent stream on every run and machine.
    entropy = [cfg["seed"]] + [zlib.crc32(k.encode()) for k in keys]
    return np.random.SeedSequence(entropy)


def save_json(obj, path: Path) -> None:
    """Write ``obj`` as indented JSON, converting numpy arrays/scalars to lists."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
