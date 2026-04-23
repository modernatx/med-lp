"""MOE wrapper — optional structural descriptors + CDR annotation via MOE moebatch.

Users must have a valid MOE license and provide the path to ``moebatch``
either via the ``MOE_PATH`` environment variable or the ``--moe-path`` CLI flag.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def run_moe_properties(
    fasta_path: Path,
    sample_id: str,
    moe_path: str,
    svl_protocol: Path,
    output_dir: Path,
    timeout: int = 1800,
    pdb_path: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Run MOE structural-descriptor calculation.

    When *pdb_path* is provided the ``descriptors_from_pdb`` SVL function is
    invoked (protonation + MM + descriptors on an existing PDB).  Otherwise
    the ``structural_descriptors`` SVL function is called which first builds a
    homology model from the FASTA sequence via ``ab_Model``.

    Parameters
    ----------
    fasta_path : Path
        Input FASTA file (used when *pdb_path* is ``None``).
    sample_id : str
        Sample identifier used in output filenames and logging.
    moe_path : str
        Path to the ``moebatch`` executable.
    svl_protocol : Path
        Path to the SVL protocol file (``structural_descriptors.svl`` or
        ``descriptors_from_pdb.svl``).
    output_dir : Path
        Directory where MOE output files are written.
    timeout : int
        Maximum seconds to wait for MOE to complete (default 1800 = 30 min).
    pdb_path : Path | None
        If given, the SVL reads the PDB directly instead of modelling from FASTA.

    Returns
    -------
    tuple[pd.DataFrame, Path]
        The descriptors DataFrame and the output PDB path.

    Raises
    ------
    FileNotFoundError
        If the SVL protocol file does not exist.
    RuntimeError
        If MOE returns a non-zero exit code or times out.
    """
    if not svl_protocol.is_file():
        raise FileNotFoundError(
            f"MOE SVL protocol not found: {svl_protocol}\nEnsure the svls/ directory is intact in the repository."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    if pdb_path is not None:
        # PDB-input mode — use descriptors_from_pdb SVL function
        svl_func = "descriptors_from_pdb"
        in_file = str(pdb_path)
    else:
        # FASTA-input mode — use structural_descriptors SVL function
        svl_func = "structural_descriptors"
        in_file = str(fasta_path)

    cmd = [
        moe_path,
        "-profile",
        "bio",
        "-load",
        str(svl_protocol),
        "-exec",
        f"{svl_func} [in_file: '{in_file}']",
    ]

    logger.info("Running MOE structural descriptors for %s …", sample_id)
    logger.debug("MOE command: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(output_dir),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"MOE properties timed out after {timeout}s for {sample_id}. "
            "Increase the timeout or check the MOE license / SVL protocol."
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"MOE properties failed for {sample_id} (exit {result.returncode}):\n"
            f"  stdout: {result.stdout[:2000]}\n"
            f"  stderr: {result.stderr[:2000]}"
        )

    # Locate outputs
    csvs = list(output_dir.glob("*.csv"))
    pdbs = list(output_dir.glob("*.pdb"))
    if not csvs:
        raise FileNotFoundError(f"MOE did not produce a CSV for {sample_id}")
    if not pdbs:
        raise FileNotFoundError(f"MOE did not produce a PDB for {sample_id}")

    df = pd.read_csv(csvs[0])
    return df, pdbs[0]


def run_moe_cdr(
    fasta_path: Path,
    sample_id: str,
    moe_path: str,
    svl_protocol: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Run MOE CDR annotation.

    Returns the CDR DataFrame with columns: ``Name``, ``CDR1``, ``CDR2``, ``CDR3``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        moe_path,
        "-profile",
        "bio",
        "-load",
        str(svl_protocol),
        "-exec",
        f"sequence_annotations [fasta: '{fasta_path}', id: '{sample_id}']",
    ]

    logger.info("Running MOE CDR annotation for %s …", sample_id)
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(output_dir))
    if result.returncode != 0:
        raise RuntimeError(f"MOE CDR annotation failed for {sample_id}: {result.stderr}")

    csvs = list(output_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"MOE did not produce CDR CSV for {sample_id}")

    df = pd.read_csv(csvs[0])
    df.columns = df.columns.str.strip()
    return df
