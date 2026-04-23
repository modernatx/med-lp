"""Visualization — score-distribution histograms.

Reimplements the original ``visualize_antibodies.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def select_top_candidates(
    df: pd.DataFrame,
    column: str,
    target_mean: float,
    n: int = 5,
) -> pd.DataFrame:
    """Select the *n* candidates closest to *target_mean* in *column*."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in the DataFrame.")
    tmp = df.copy()
    tmp["_diff"] = (tmp[column] - target_mean).abs()
    top = tmp.sort_values("_diff").head(n).drop(columns=["_diff"])
    return top


def _get_plot_densities(
    data: np.ndarray,
    low: float,
    high: float,
    num_bins: int = 20,
) -> tuple[np.ndarray, list[float]]:
    """Compute bin edges and frequency-percent densities."""
    bins = np.linspace(low, high, num_bins)
    density: list[float] = []
    n = len(data)
    for i in range(len(bins) - 1):
        lower, upper = bins[i], bins[i + 1]
        count = sum(1 for v in data if (lower <= v < upper) or (i == len(bins) - 2 and v == upper))
        density.append(count / n * 100 if n > 0 else 0)
    return bins, density


def plot_distribution(
    reference_scores: np.ndarray,
    xlabel: str,
    ylabel: str,
    sample_id: str,
    output_dir: Path,
    target: float | None = None,
) -> Path:
    """Create a histogram density plot with mean ± σ lines.

    Returns the path to the saved PNG.
    """
    bins, density = _get_plot_densities(
        reference_scores, float(reference_scores.min()), float(reference_scores.max()), 20
    )

    fig, ax = plt.subplots()
    ax.hist(bins[:-1], bins, weights=density, color="lightskyblue")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    avg = float(np.mean(reference_scores))
    std = float(np.std(reference_scores))
    for val in (avg, avg + std, avg - std):
        ax.axvline(val, color="#e01b34", linestyle="dashed")

    if target is not None:
        ax.axvline(target, color="darkgreen", linestyle="dotted")
        ax.text(
            target,
            ax.get_ylim()[0],
            sample_id,
            rotation=270,
            verticalalignment="bottom",
            fontsize=10,
            color="darkgreen",
            fontweight="bold",
        )

    plt.text(
        ax.get_xlim()[0] + 0.05 * (ax.get_xlim()[1] - ax.get_xlim()[0]),
        ax.get_ylim()[1] * 0.9,
        f"Mean: {avg:.3f}\nStd Dev: {std:.3f}",
        fontsize=10,
    )
    plt.title("Distribution of Marketed Antibodies Scores", fontsize=15, fontweight="bold")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{sample_id}.total_score.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def visualize_results(
    scored_csv: Path,
    marketed_csv: Path,
    output_dir: Path,
    top_n: int = 5,
) -> list[Path]:
    """Generate distribution plots for the top candidates.

    Returns list of generated PNG paths.
    """
    marketed = pd.read_csv(marketed_csv)
    scored = pd.read_csv(scored_csv)

    if "total_score" not in marketed.columns or "total_score" not in scored.columns:
        logger.warning("Cannot visualize — 'total_score' column missing.")
        return []

    mean_score = marketed["total_score"].mean()
    top = select_top_candidates(scored, "total_score", mean_score, top_n)

    plots: list[Path] = []
    for _, row in top.iterrows():
        sample = str(row["name"])
        score = float(row["total_score"])
        p = plot_distribution(
            marketed["total_score"].values,
            "Total Score",
            "Frequency Percent (%)",
            sample,
            output_dir,
            target=score,
        )
        plots.append(p)
        logger.info("Plot saved: %s", p)

    return plots
