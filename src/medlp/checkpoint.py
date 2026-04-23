"""Per-step-per-sample checkpoint detection and cached result loading.

When a pipeline run is resumed (same output directory), completed steps
are detected by checking for their canonical output files.  If the file
exists **and** ``force_rerun`` is ``False``, the cached result is loaded
instead of recomputing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Canonical output-file paths per step
# ---------------------------------------------------------------------------


def _step_output_path(step: str, sample_id: str, samples_dir: Path) -> Optional[Path]:
    """Return the canonical checkpoint file for *step* / *sample_id*.

    Returns ``None`` if the step has no file-based checkpoint.
    """
    paths = {
        "igblast": samples_dir / sample_id / "igblast" / f"{sample_id}.igblast.txt",
        "structure": samples_dir / sample_id / "structure" / f"{sample_id}.pdb",
        "descriptors": samples_dir / sample_id / "descriptors" / f"{sample_id}.descriptors.csv",
        "cdr": samples_dir / sample_id / "cdr" / f"{sample_id}.cdr.csv",
        "tango": samples_dir / sample_id / "tango" / sample_id / f"{sample_id}.aggregated_results.csv",
        "netmhcii": samples_dir / sample_id / "netmhcii" / sample_id / f"{sample_id}.netmhcii_filtered.csv",
        "score": samples_dir / sample_id / "scored" / f"{sample_id}.scored.csv",
    }
    return paths.get(step)


def is_step_complete(step: str, sample_id: str, samples_dir: Path) -> bool:
    """Return ``True`` if *step* has already been completed for *sample_id*.

    Checks that the canonical output file exists and is non-empty.
    """
    path = _step_output_path(step, sample_id, samples_dir)
    if path is None:
        return False
    return path.is_file() and path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Cached result loaders
# ---------------------------------------------------------------------------


def load_igblast_result(sample_id: str, samples_dir: Path) -> Any:
    """Reload a cached ``IgBlastResult`` from the saved igblast text file."""
    from medlp.igblast import IgBlastResult, _parse_igblast_output

    path = _step_output_path("igblast", sample_id, samples_dir)
    if path is None or not path.is_file():
        return IgBlastResult()
    raw = path.read_text()
    return _parse_igblast_output(raw)


def load_structure_path(sample_id: str, samples_dir: Path) -> Optional[Path]:
    """Return the cached PDB path, or ``None`` if not present."""
    path = _step_output_path("structure", sample_id, samples_dir)
    if path is not None and path.is_file():
        return path
    return None


def load_descriptors(sample_id: str, samples_dir: Path) -> Any:
    """Reload cached ``StructuralDescriptors`` from the saved CSV."""
    from medlp.descriptors import StructuralDescriptors

    path = _step_output_path("descriptors", sample_id, samples_dir)
    if path is None or not path.is_file():
        return StructuralDescriptors()
    try:
        df = pd.read_csv(path)
        if df.empty:
            return StructuralDescriptors()
        row = df.iloc[0]
        return StructuralDescriptors(
            BSA_LC_HC=float(row.get("BSA_LC_HC", np.nan)),
            pro_pI_3D=float(row.get("pro_pI_3D", np.nan)),
            dip_hyd_ratio=float(row.get("dip_hyd_ratio", np.nan)),
            patch_ratio=float(row.get("patch_ratio", np.nan)),
            HI=float(row.get("HI", np.nan)),
        )
    except Exception as exc:
        logger.warning("Failed to load cached descriptors for %s: %s", sample_id, exc)
        return StructuralDescriptors()


def load_cdr_annotation(sample_id: str, samples_dir: Path) -> Any:
    """Reload cached ``PairCDRAnnotation`` from the saved CDR CSV."""
    from medlp.cdr import CDRAnnotation, PairCDRAnnotation

    path = _step_output_path("cdr", sample_id, samples_dir)
    if path is None or not path.is_file():
        return PairCDRAnnotation()
    try:
        df = pd.read_csv(path)
        pair = PairCDRAnnotation()
        for _, row in df.iterrows():
            chain_type = str(row.get("chain_type", ""))
            ann = CDRAnnotation(
                chain_name=str(row.get("chain_name", "")),
                chain_type=chain_type,
                CDR1=str(row.get("CDR1", "")),
                CDR2=str(row.get("CDR2", "")),
                CDR3=str(row.get("CDR3", "")),
            )
            if chain_type == "light":
                pair.light = ann
            elif chain_type == "heavy":
                pair.heavy = ann
        return pair
    except Exception as exc:
        logger.warning("Failed to load cached CDR for %s: %s", sample_id, exc)
        return PairCDRAnnotation()


def load_tango_result(sample_id: str, samples_dir: Path) -> Any:
    """Reload cached ``TangoResult`` from the aggregated CSV."""
    from medlp.tango import TangoResult

    path = _step_output_path("tango", sample_id, samples_dir)
    if path is None or not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        result = TangoResult()
        for _, row in df.iterrows():
            seq_name = str(row.get("Sequence", ""))
            if "_VL" in seq_name:
                result.light_agg = float(row["Aggregation"])
            elif "_VH" in seq_name:
                result.heavy_agg = float(row["Aggregation"])
        return result
    except Exception as exc:
        logger.warning("Failed to load cached TANGO for %s: %s", sample_id, exc)
        return None


def load_netmhcii_result(sample_id: str, samples_dir: Path) -> Any:
    """Reload cached ``NetMHCIIResult`` from the filtered CSV."""
    from medlp.netmhcii import NetMHCIIResult

    path = _step_output_path("netmhcii", sample_id, samples_dir)
    if path is None or not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        return NetMHCIIResult(filtered_df=df)
    except Exception as exc:
        logger.warning("Failed to load cached NetMHCII for %s: %s", sample_id, exc)
        return None


def load_scored_dataframe(sample_id: str, samples_dir: Path) -> Optional[pd.DataFrame]:
    """Reload a cached per-sample scored DataFrame."""
    path = _step_output_path("score", sample_id, samples_dir)
    if path is None or not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.warning("Failed to load cached score for %s: %s", sample_id, exc)
        return None
