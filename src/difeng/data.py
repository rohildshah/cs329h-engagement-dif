"""Data loading and preprocessing for KuaiRand-Pure.

Turns the raw random-exposure log into a view-level table of binary engagement
signals plus user groupings, and compresses it into weighted response patterns
for fast marginal-likelihood fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Raw KuaiRand column name for each signal name used in this project.
SIGNAL_COLUMNS = {
    "click": "is_click",
    "long_view": "long_view",
    "like": "is_like",
    "follow": "is_follow",
    "comment": "is_comment",
    "forward": "is_forward",
    "hate": "is_hate",
    "profile": "is_profile_enter",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML analysis configuration (defaults to ``config.yaml`` at the repo root)."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def build_views(cfg: dict) -> pd.DataFrame:
    """Build the view-level table from the raw KuaiRand-Pure files.

    Returns one row per random-exposure view in the configured tabs, with one
    0/1 column per signal, ``user_id`` and one column per grouping holding the
    group label (``NaN`` if the user's raw value is not in any bin).
    """
    raw = PROJECT_ROOT / cfg["data"]["raw_dir"]
    log_path = raw / cfg["data"]["random_log"]
    users_path = raw / cfg["data"]["user_features"]
    if not log_path.exists():
        raise FileNotFoundError(
            f"{log_path} not found. Run `make data` (scripts/00_download_data.sh) first."
        )

    usecols = ["user_id", "video_id", "tab", "is_rand"] + list(SIGNAL_COLUMNS.values())
    log = pd.read_csv(log_path, usecols=usecols)
    if not (log["is_rand"] == 1).all():
        raise ValueError("Expected only random-exposure views (is_rand == 1) in the random log.")
    # Keep only the main feed: other tabs have almost no clicks, so the click
    # signal (and everything nested under it) would mean something different there.
    log = log[log["tab"].isin(cfg["data"]["tabs"])]

    views = pd.DataFrame({"user_id": log["user_id"].to_numpy(), "video_id": log["video_id"].to_numpy()})
    for name in cfg["signals"]:
        views[name] = log[SIGNAL_COLUMNS[name]].to_numpy().astype(np.int8)

    users = pd.read_csv(users_path)
    for gname, spec in cfg["groupings"].items():
        # Map each raw category string (e.g. "(10,50]") to its coarser bin label;
        # unmapped values (e.g. UNKNOWN activity) become NaN and are excluded later.
        lookup = {}
        for label, raw_values in spec["bins"].items():
            for v in raw_values:
                lookup[str(v)] = label
        labels = users[spec["column"]].astype(str).map(lookup)
        views[gname] = views["user_id"].map(dict(zip(users["user_id"], labels)))
    return views.reset_index(drop=True)


@dataclass
class PatternData:
    """Views compressed to unique (group, response pattern) rows.

    Attributes
    ----------
    Y : (P, K) int array of 0/1 responses, one row per unique pattern.
    group : (P,) int array, group index of each pattern (0 = reference group).
    counts : (P,) float array, number of views with that pattern.
    group_labels : list of group names, index-aligned with ``group``.
    signals : list of signal names, column-aligned with ``Y``.
    user_pattern : optional (U, P) scipy.sparse matrix with the count of each
        pattern for each user; used for the cluster bootstrap over users.
    """

    Y: np.ndarray
    group: np.ndarray
    counts: np.ndarray
    group_labels: list
    signals: list
    user_pattern: object = None

    @property
    def n_groups(self) -> int:
        """Number of groups."""
        return len(self.group_labels)

    @property
    def n_views(self) -> float:
        """Total number of views (sum of pattern counts)."""
        return float(self.counts.sum())

    def with_counts(self, counts: np.ndarray) -> "PatternData":
        """Copy with replaced pattern counts (used by the bootstrap)."""
        return PatternData(self.Y, self.group, np.asarray(counts, float), self.group_labels, self.signals, None)

    def subset_group(self, g: int) -> "PatternData":
        """Patterns of a single group, re-indexed as group 0."""
        m = self.group == g
        return PatternData(self.Y[m], np.zeros(m.sum(), int), self.counts[m], [self.group_labels[g]], self.signals, None)


def compress(views: pd.DataFrame, signals: list, grouping: str | None, group_order: list | None,
             with_users: bool = True) -> PatternData:
    """Compress a view table into unique response patterns per group.

    Parameters
    ----------
    views : view-level table from :func:`build_views`.
    signals : signal columns to use, in model order.
    grouping : grouping column, or ``None`` to treat all views as one group.
    group_order : group labels in order; the first is the reference group.
    with_users : also build the user x pattern count matrix for bootstrapping.
    """
    import scipy.sparse as sp

    df = views
    if grouping is None:
        df = df.assign(_g="all")
        grouping, group_order = "_g", ["all"]
    df = df[df[grouping].isin(group_order)]  # drops users outside every bin
    gidx = pd.Categorical(df[grouping], categories=group_order).codes.astype(np.int64)

    Ymat = df[signals].to_numpy().astype(np.int64)
    # Encode (group, pattern) as one integer key: group * 2^K + bit pattern.
    K = len(signals)
    key = gidx * (1 << K) + (Ymat * (1 << np.arange(K))).sum(1)
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)

    # Decode the keys back into group index and 0/1 pattern.
    group = uniq >> K
    bits = uniq & ((1 << K) - 1)
    Y = ((bits[:, None] >> np.arange(K)) & 1).astype(np.int64)

    user_pattern = None
    if with_users:
        # Sparse (user x pattern) count matrix: entry (u, p) = number of user u's
        # views with pattern p. The bootstrap reweights its rows.
        uid, ucode = np.unique(df["user_id"].to_numpy(), return_inverse=True)
        user_pattern = sp.csr_matrix(
            (np.ones(len(df)), (ucode, inv)), shape=(len(uid), len(uniq))
        )
    return PatternData(Y, group, counts.astype(float), list(group_order), list(signals), user_pattern)


def load_views(cfg: dict, rebuild: bool = False) -> pd.DataFrame:
    """Load the processed view table, building it from raw data if needed."""
    out = PROJECT_ROOT / cfg["data"]["processed"]
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    views = build_views(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    views.to_parquet(out, index=False)
    return views


def subsample_users(views: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Keep a random fraction of users (all their views); used by the quickstart."""
    rng = np.random.default_rng(seed)
    users = views["user_id"].unique()
    keep = rng.choice(users, size=max(1, int(frac * len(users))), replace=False)
    return views[views["user_id"].isin(keep)].reset_index(drop=True)
