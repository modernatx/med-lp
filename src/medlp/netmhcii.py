"""NetMHCII immunogenicity prediction.

Wraps the IEDB MHC class II binding prediction tool (``mhc_II_binding.py``).
The tool is publicly available from https://tools.iedb.org/mhcii/download/
but requires agreement to the IEDB license.

Users must download and install it separately, then provide the path via
``NETMHCII_PATH`` env-var or ``--netmhcii-path`` CLI flag.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
from Bio import SeqIO

logger = logging.getLogger(__name__)


@dataclass
class NetMHCIIResult:
    """Filtered NetMHCII results for an antibody pair."""

    filtered_df: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())

    @property
    def is_empty(self) -> bool:
        return self.filtered_df.empty


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_alleles(alleles_path: Path) -> str:
    """Read HLA alleles from a text file (one per line) and return comma-separated."""
    alleles = []
    with open(alleles_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                alleles.append(line)
    return ",".join(alleles)


def _filter_netmhcii(results_path: Path, rank_filter: float) -> pd.DataFrame:
    """Filter NetMHCII results by percentile rank."""
    df = pd.read_csv(results_path, delimiter="\t")
    return df[df["percentile_rank"] <= rank_filter].sort_values(by=["seq_num", "start", "end"])


def _map_sequences(filtered_df: pd.DataFrame, fasta_path: Path) -> pd.DataFrame:
    """Map sequence numbers back to original sequence names and full sequences."""
    sequences: dict[str, str] = {}
    for rec in SeqIO.parse(str(fasta_path), "fasta"):
        sequences[rec.id] = str(rec.seq)

    filtered_df = filtered_df.copy()
    filtered_df["sequence_name"] = None
    filtered_df["sequence"] = None

    for seq_num in filtered_df["seq_num"].unique():
        core_peptides = filtered_df[filtered_df["seq_num"] == seq_num]["core_peptide"].unique()
        for seq_name, sequence in sequences.items():
            if all(cp in sequence for cp in core_peptides):
                mask = filtered_df["seq_num"] == seq_num
                filtered_df.loc[mask, "sequence_name"] = seq_name
                filtered_df.loc[mask, "sequence"] = sequence
                break

    return filtered_df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_netmhcii(
    fasta_path: Path,
    sample_id: str,
    netmhcii_path: str,
    output_dir: Path,
    *,
    alleles_path: Optional[Path] = None,
    alleles_str: Optional[str] = None,
    method: str = "netmhciipan_el",
    lengths: int = 15,
    rank_filter: float = 1.0,
) -> NetMHCIIResult:
    """Run NetMHCII prediction and return filtered results.

    Parameters
    ----------
    fasta_path : Path
        FASTA with VL + VH sequences.
    sample_id : str
        Sample identifier.
    netmhcii_path : str
        Path to ``mhc_II_binding.py``.
    output_dir : Path
        Output directory for raw and filtered results.
    alleles_path : Optional[Path]
        Text file with HLA alleles (one per line).
    alleles_str : Optional[str]
        Pre-formatted comma-separated allele string (overrides *alleles_path*).
    method : str
        NetMHCII prediction method.
    lengths : int
        Peptide length.
    rank_filter : float
        Percentile rank cutoff for filtering.

    Returns
    -------
    NetMHCIIResult
        Filtered NetMHCII prediction results.

    Raises
    ------
    ValueError
        If neither *alleles_path* nor *alleles_str* is provided.
    RuntimeError
        If the NetMHCII subprocess returns a non-zero exit code.
    FileNotFoundError
        If the NetMHCII script is not found at the specified path.
    """
    sample_out = output_dir / sample_id
    sample_out.mkdir(parents=True, exist_ok=True)

    # Resolve netmhcii_path: accept either mhc_II_binding.py or its parent dir
    script_path = Path(netmhcii_path)
    if script_path.is_dir():
        script_path = script_path / "mhc_II_binding.py"
    if not script_path.is_file():
        raise FileNotFoundError(
            f"NetMHCII script not found: {script_path}\n"
            "Provide the path to 'mhc_II_binding.py' or its parent directory."
        )
    # NetMHCII must run from its own directory to find sibling modules
    netmhcii_cwd = script_path.parent

    # Determine alleles
    if alleles_str is None:
        if alleles_path is None:
            raise ValueError("Either alleles_path or alleles_str must be provided for NetMHCII.")
        alleles_str = _read_alleles(alleles_path)

    n_alleles = len(alleles_str.split(","))
    length_str = ",".join([str(lengths)] * n_alleles)

    raw_output = sample_out / f"{sample_id}.netmhcii_all_results.txt"

    cmd = [
        "python",
        str(script_path),
        method,
        alleles_str,
        str(fasta_path.resolve()),
        length_str,
    ]

    logger.info("Running NetMHCII for sample %s …", sample_id)
    with open(raw_output, "w") as stdout_file:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(netmhcii_cwd),
        )

    if result.returncode != 0:
        logger.error("NetMHCII failed for %s: %s", sample_id, result.stderr)
        raise RuntimeError(f"NetMHCII failed for {sample_id}: {result.stderr}")

    # Filter results
    try:
        filtered = _filter_netmhcii(raw_output, rank_filter)
    except Exception as exc:
        logger.warning("NetMHCII filtering failed for %s: %s", sample_id, exc)
        return NetMHCIIResult()

    if filtered.empty:
        logger.warning("No epitopes passed rank filter for %s", sample_id)
        return NetMHCIIResult()

    # Map sequences
    mapped = _map_sequences(filtered, fasta_path)
    filtered_csv = sample_out / f"{sample_id}.netmhcii_filtered.csv"
    mapped.to_csv(filtered_csv, index=False)

    return NetMHCIIResult(filtered_df=mapped)
