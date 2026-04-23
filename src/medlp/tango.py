"""TANGO aggregation-propensity prediction.

TANGO (``agadirwrapper``) requires a commercial license.  Users must install
it separately and provide the path via ``TANGO_PATH`` env-var or ``--tango-path``.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class TangoResult:
    """Aggregated TANGO results for an antibody pair."""

    heavy_agg: float = np.nan
    light_agg: float = np.nan

    @property
    def total_agg(self) -> float:
        """Weighted average of heavy and light aggregation."""
        return float(np.nanmean([self.heavy_agg, self.light_agg]))

    def to_dict(self) -> dict[str, float]:
        return {
            "heavy_agg": self.heavy_agg,
            "light_agg": self.light_agg,
        }


# ---------------------------------------------------------------------------
# Run TANGO
# ---------------------------------------------------------------------------


def _run_tango_binary(
    fasta_path: Path,
    tango_path: str,
    output_dir: Path,
    tango_options: Optional[str] = None,
) -> list[Path]:
    """Execute the TANGO ``agadirwrapper`` and return the residue-output paths.

    ``agadirwrapper`` reads a **filename** from stdin (not FASTA content) and
    expects an ``Options.txt`` file in the current working directory.
    If *tango_options* is provided, it is copied into *output_dir* as
    ``Options.txt`` before execution.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # agadirwrapper requires Options.txt in its CWD
    opts_dest = output_dir / "Options.txt"
    if tango_options is not None:
        src = Path(tango_options)
        if src.is_file():
            shutil.copy2(str(src), str(opts_dest))
            logger.info("Copied TANGO options %s → %s", src.name, opts_dest)
        else:
            logger.warning("TANGO options file not found: %s", tango_options)
    elif not opts_dest.exists():
        logger.warning("No Options.txt in %s — TANGO may use built-in defaults", output_dir)

    # agadirwrapper reads a *filename* from stdin (not FASTA content).
    # Copy the FASTA into the working directory so the binary can find it.
    local_fasta = output_dir / fasta_path.name
    if not local_fasta.exists() or local_fasta.resolve() != fasta_path.resolve():
        shutil.copy2(str(fasta_path), str(local_fasta))

    logger.info("Running TANGO on %s …", fasta_path.name)
    result = subprocess.run(
        [tango_path],
        input=local_fasta.name,  # pass filename, not content
        capture_output=True,
        text=True,
        cwd=str(output_dir),
        timeout=60,  # should finish in < 3 s
    )
    if result.returncode != 0:
        logger.error(
            "TANGO failed (rc=%d): stdout=%s stderr=%s", result.returncode, result.stdout[:500], result.stderr[:500]
        )
        raise RuntimeError(f"TANGO failed: {result.stderr}")

    # TANGO writes per-chain files like PSX<chain>_tangoresidue.out (with data)
    # and a combined PSX_tangoresidue.out (may be header-only).
    # Prefer the per-chain files which always contain actual residue data.
    all_residue = sorted(output_dir.glob("*tangoresidue.out"))
    # Separate the bare PSX_tangoresidue.out (header-only placeholder) from
    # the per-chain files like PSX<sampleid>_<chain>_tangoresidue.out.
    per_chain_files = [f for f in all_residue if f.name != "PSX_tangoresidue.out"]
    if per_chain_files:
        return per_chain_files
    # Fall back to any tangoresidue.out (older TANGO versions)
    if all_residue:
        return all_residue
    # Last resort: any .out file
    out_files = sorted(output_dir.glob("*.out"))
    if out_files:
        return out_files
    raise FileNotFoundError(f"TANGO did not produce residue output in {output_dir}")


def _aggregate_tango(residue_paths: list[Path]) -> pd.DataFrame:
    """Aggregate residue-level TANGO results by chain.

    Handles two output formats:
    - **Per-chain files** (no header, whitespace-separated):
      ``protein_name  position  amino_acid  value``
    - **Combined file** (tab-separated with header):
      ``protein name\\tposition\\tamino acid\\tvalue``

    Returns DataFrame with columns ``Sequence`` and ``Aggregation``.
    """
    _COL_NAMES = ["protein name", "position", "amino acid", "value"]
    frames: list[pd.DataFrame] = []
    for path in residue_paths:
        # Sniff whether the file has a header
        first_line = path.read_text().split("\n", 1)[0]
        if "protein name" in first_line:
            # Tab-separated with header (combined file format)
            df = pd.read_csv(path, sep="\t")
        else:
            # Tab-separated, no header (per-chain file format)
            df = pd.read_csv(path, sep="\t", header=None, names=_COL_NAMES)
        if not df.empty:
            frames.append(df)

    if not frames:
        raise ValueError("All TANGO residue files were empty")

    merged = pd.concat(frames, ignore_index=True)
    agg = merged.groupby("protein name")["value"].sum().reset_index()
    agg = agg.rename(columns={"protein name": "Sequence", "value": "Aggregation"})
    return agg


def _parse_aggregated(agg_df: pd.DataFrame) -> TangoResult:
    """Parse aggregated DataFrame into a :class:`TangoResult`."""
    result = TangoResult()
    for _, row in agg_df.iterrows():
        seq_name = str(row["Sequence"])
        if "_VL" in seq_name:
            result.light_agg = float(row["Aggregation"])
        elif "_VH" in seq_name:
            result.heavy_agg = float(row["Aggregation"])
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_tango(
    fasta_path: Path,
    sample_id: str,
    tango_path: str,
    output_dir: Path,
    tango_options: Optional[str] = None,
) -> TangoResult:
    """Run TANGO and return aggregated results for an antibody pair.

    Parameters
    ----------
    fasta_path : Path
        FASTA file with VL + VH sequences.
    sample_id : str
        Identifier for this sample.
    tango_path : str
        Path to the ``agadirwrapper`` binary.
    output_dir : Path
        Directory for intermediate and final outputs.
    tango_options : Optional[str]
        Path to the TANGO ``Options.txt`` file.  Copied into the run directory
        so that ``agadirwrapper`` can find it in the CWD.

    Returns
    -------
    TangoResult
        Aggregated TANGO aggregation scores for VH and VL chains.
    """
    sample_out = output_dir / sample_id
    sample_out.mkdir(parents=True, exist_ok=True)

    residue_paths = _run_tango_binary(fasta_path, tango_path, sample_out, tango_options)
    agg_df = _aggregate_tango(residue_paths)

    # Save aggregated CSV
    agg_df.to_csv(sample_out / f"{sample_id}.aggregated_results.csv", index=False)

    return _parse_aggregated(agg_df)
