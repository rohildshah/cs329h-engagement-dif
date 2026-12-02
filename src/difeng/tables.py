"""Small helpers for writing LaTeX tables (booktabs)."""
from pathlib import Path

from .data import PROJECT_ROOT


def table_dir(ctx) -> Path:
    """paper/tables (or paper/tables/quick in quick mode)."""
    d = PROJECT_ROOT / "paper" / "tables" / ("quick" if ctx["quick"] else "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def write(ctx, name: str, body: str) -> None:
    path = table_dir(ctx) / f"{name}.tex"
    path.write_text(body)
    print(body)


def esc(s) -> str:
    return str(s).replace("_", r"\_").replace("<=", r"$\le$").replace(">", r"$>$").replace("%", r"\%")
