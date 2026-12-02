"""Shared matplotlib style for paper figures (print, light background)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Categorical slots in fixed order (validated palette; first three pass all-pairs CVD checks).
GROUP_COLORS = ["#257de0", "#f47230", "#00b894"]
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#dc3c3d"])
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

GROUPING_TITLES = {"activity": "Activity level", "account_age": "Account age (days)",
                   "creator": "Creator status", "follows": "Accounts followed"}
SIGNAL_LABELS = {"click": "click", "long_view": "long view", "like": "like", "follow": "follow",
                 "comment": "comment", "forward": "forward", "hate": "hate", "profile": "profile"}


def setup_style() -> None:
    """Apply consistent, recessive axes styling."""
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.5, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def save(fig, path) -> None:
    """Save as PDF (for LaTeX) and PNG (for quick viewing)."""
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
