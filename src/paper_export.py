"""Helpers to export figures and LaTeX tables directly into ``paper/``."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def get_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing ``paper/`` and ``src/``."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "paper").is_dir() and (candidate / "src").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing both 'paper/' and 'src/'."
    )


def get_paper_dirs(root: Path | None = None) -> tuple[Path, Path]:
    """Return ``(figures_dir, tables_dir)`` under ``paper/``, creating them if needed."""
    project_root = root or get_project_root()
    figures_dir = project_root / "paper" / "figures"
    tables_dir = project_root / "paper" / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir, tables_dir


def save_figure(
    fig: Any,
    filename: str,
    *,
    dpi: int = 300,
    root: Path | None = None,
) -> Path:
    """Save a Matplotlib figure into ``paper/figures/<filename>``."""
    figures_dir, _ = get_paper_dirs(root)
    out_path = figures_dir / filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return out_path


def save_latex_table(
    df: Any,
    filename: str,
    *,
    caption: str | None = None,
    label: str | None = None,
    float_format: str = "%.4f",
    index: bool = False,
    root: Path | None = None,
) -> Path:
    """Export a pandas DataFrame as a LaTeX table into ``paper/tables/<filename>``."""
    _, tables_dir = get_paper_dirs(root)
    out_path = tables_dir / filename
    latex_str = df.to_latex(
        index=index,
        float_format=float_format,
        caption=caption,
        label=label,
        escape=True,
    )
    out_path.write_text(latex_str, encoding="utf-8")
    return out_path
