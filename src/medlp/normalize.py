"""Normalization — Z-score normalization against a marketed-antibody reference.

Faithful reimplementation of the original ``normalize_antibodies.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column groups (must match original pipeline exactly)
# ---------------------------------------------------------------------------

DESCRIPTOR_COLUMNS = [
    "BSA_LC_HC",
    "pro_pI_3D",
    "dip_hyd_ratio",
    "patch_ratio",
    "HI",
    "average_humanness",
    "chem_liabilities",
    "total_agg",
    "total_immuno",
]

STRUCTURE_DESCRIPTOR_COLUMNS = [
    "BSA_LC_HC",
    "pro_pI_3D",
    "dip_hyd_ratio",
    "patch_ratio",
    "HI",
]

SEQ_DESCRIPTOR_COLUMNS = [
    "average_humanness",
    "chem_liabilities",
    "total_agg",
    "total_immuno",
]

# Columns whose absolute deviation is penalized (more negative = worse)
NEG_ABS_COLUMNS = ["dip_hyd_ratio", "patch_ratio"]

# Columns where lower raw values are better → reverse the Z-score sign
REVERSE_COLUMNS = ["chem_liabilities", "HI", "total_agg", "total_immuno"]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _sign_change(x: float, cutoff: float) -> float:
    """Reverse sign for values above *cutoff*."""
    return -x if x > cutoff else x


def _cap_score(x: float, cutoff: float = 3.0) -> float:
    """Clamp *x* to [-cutoff, +cutoff]."""
    return max(min(x, cutoff), -cutoff)


def _find_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and std for descriptor columns."""
    return df[DESCRIPTOR_COLUMNS].agg(["mean", "std"])


def _normalize_descriptors(
    target_descriptors: pd.DataFrame,
    summary_stats: pd.DataFrame,
) -> pd.DataFrame:
    """Z-score normalize descriptors, apply caps and sign transformations."""
    norm = (target_descriptors - summary_stats.loc["mean"]) / summary_stats.loc["std"]

    # Cap at ±3
    norm = norm.apply(lambda col: col.apply(lambda x: _cap_score(x, 3.0)))

    # Negative-absolute columns
    norm[NEG_ABS_COLUMNS] = -norm[NEG_ABS_COLUMNS].abs()

    # Reverse columns
    norm[REVERSE_COLUMNS] = -norm[REVERSE_COLUMNS]

    # Special pI treatment: reverse sign beyond cutoff of 8.5
    pi_cutoff = (8.5 - summary_stats.loc["mean", "pro_pI_3D"]) / summary_stats.loc["std", "pro_pI_3D"]
    norm["pro_pI_3D"] = norm["pro_pI_3D"].apply(lambda x: _sign_change(x, pi_cutoff))

    return norm


def _calculate_scores(norm: pd.DataFrame) -> pd.DataFrame:
    """Add ``_norm`` suffix, compute structure / sequence / total scores."""
    norm.columns = [c + "_norm" for c in DESCRIPTOR_COLUMNS]

    struct_cols = [c + "_norm" for c in STRUCTURE_DESCRIPTOR_COLUMNS]
    seq_cols = [c + "_norm" for c in SEQ_DESCRIPTOR_COLUMNS]

    norm["structure_score"] = norm[struct_cols].sum(axis=1)
    norm["seq_score"] = norm[seq_cols].sum(axis=1)
    norm["total_score"] = norm["structure_score"] + norm["seq_score"]

    return norm


def _classify_antibody(
    seq_score: float,
    struct_score: float,
    ref_seq_mean: float,
    ref_struct_mean: float,
) -> int:
    """Assign a developability class (1-4) based on marketed-antibody means.

    =====  =======================  ===========================
    Class  Sequence score           Structure score
    =====  =======================  ===========================
    1      > marketed mean           > marketed mean
    2      < marketed mean           > marketed mean
    3      > marketed mean           < marketed mean
    4      < marketed mean           < marketed mean
    =====  =======================  ===========================
    """
    seq_above = seq_score > ref_seq_mean
    struct_above = struct_score > ref_struct_mean
    if seq_above and struct_above:
        return 1
    if not seq_above and struct_above:
        return 2
    if seq_above and not struct_above:
        return 3
    return 4


def _calculate_percentiles(
    norm: pd.DataFrame,
    reference_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Add percentile columns based on reference distribution."""
    norm["percentile"] = norm["total_score"].apply(lambda x: (reference_scores["total_score"] < x).mean() * 100)
    norm["struct_percentile"] = norm["structure_score"].apply(
        lambda x: (reference_scores["structure_score"] < x).mean() * 100
    )
    norm["seq_percentile"] = norm["seq_score"].apply(lambda x: (reference_scores["seq_score"] < x).mean() * 100)
    return norm


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def normalize_scores(
    reference_df: pd.DataFrame,
    target_df: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize *target_df* descriptors using *reference_df* statistics.

    Parameters
    ----------
    reference_df : pd.DataFrame
        DataFrame of marketed / reference antibodies with descriptor columns.
    target_df : pd.DataFrame
        DataFrame of new antibodies to normalize.

    Returns
    -------
    pd.DataFrame
        *target_df* with additional ``*_norm``, score, and percentile columns.
    """
    summary = _find_summary_stats(reference_df)
    target_desc = target_df[DESCRIPTOR_COLUMNS].copy()
    norm = _normalize_descriptors(target_desc, summary)
    scored = _calculate_scores(norm)

    # Reference scores for percentile calculation
    if "total_score" not in reference_df.columns:
        ref_desc = reference_df[DESCRIPTOR_COLUMNS].copy()
        ref_norm = _normalize_descriptors(ref_desc, summary)
        ref_scored = _calculate_scores(ref_norm)
    else:
        ref_scored = reference_df

    scored = _calculate_percentiles(scored, ref_scored)

    # Classify antibodies based on seq_score and structure_score vs. marketed means
    ref_seq_mean = ref_scored["seq_score"].mean()
    ref_struct_mean = ref_scored["structure_score"].mean()
    scored["class"] = scored.apply(
        lambda r: _classify_antibody(r["seq_score"], r["structure_score"], ref_seq_mean, ref_struct_mean),
        axis=1,
    )

    return target_df.join(scored)


def normalize_antibodies(
    scored_path: Path,
    marketed_path: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Normalize scored antibodies from CSV files.

    Parameters
    ----------
    scored_path : Path
        CSV of newly scored antibodies.
    marketed_path : Path | None
        CSV of marketed antibody reference (if ``None``, self-normalize).
    output_dir : Path | None
        Where to write the output CSV.

    Returns
    -------
    Path
        Path to the normalized output CSV.
    """
    scored = pd.read_csv(scored_path)

    if output_dir is None:
        output_dir = scored_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    if marketed_path is not None:
        marketed = pd.read_csv(marketed_path)
        normalized = normalize_scores(marketed, scored)
        out_path = output_dir / "normalizedNewAntibodies.csv"
    else:
        normalized = normalize_scores(scored, scored)
        out_path = output_dir / "normalizedMarketedAntibodies.csv"

    normalized.to_csv(out_path, index=False)
    logger.info("Normalized antibodies written to %s", out_path)
    return out_path
