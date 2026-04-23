"""IgBLAST runner — humanness scoring and germline identification.

Wraps ``igblastp`` and manages the germline V-gene database.

IgBLAST requires two things to work correctly:

1. The ``IGDATA`` environment variable pointing to the directory containing
   ``internal_data/`` and ``optional_file/`` (shipped with IgBLAST, installed
   by pixi under ``share/igblast/``).
2. A germline V-gene database for ``-germline_db_V``.  By default we use the
   built-in NCBI ``internal_data/<species>/<species>_V`` database that ships
   with IgBLAST (204 human protein V-gene sequences).

For higher-resolution IMGT germline databases, users can:
  - Download raw FASTA from https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/
  - Process with ``edit_imgt_file.pl`` (included in the IgBLAST release)
  - Build with ``makeblastdb`` and pass via ``--igblast-db``
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# IGDATA detection
# ---------------------------------------------------------------------------


def _find_igdata() -> Optional[Path]:
    """Auto-detect the ``IGDATA`` directory.

    Searches (in order):
      1. ``$IGDATA`` environment variable
      2. pixi / conda environment ``share/igblast/`` relative to the
         ``igblastp`` binary
    """
    # 1. Explicit env var
    env_val = os.environ.get("IGDATA")
    if env_val and Path(env_val).is_dir():
        return Path(env_val)

    # 2. Relative to igblastp binary (pixi / conda layout):
    #    <prefix>/bin/igblastp  →  <prefix>/share/igblast
    igblastp = shutil.which("igblastp")
    if igblastp:
        prefix = Path(igblastp).resolve().parent.parent
        candidate = prefix / "share" / "igblast"
        if candidate.is_dir():
            return candidate

    return None


# ---------------------------------------------------------------------------
# Germline database helpers
# ---------------------------------------------------------------------------


def _get_builtin_db(species: str = "human") -> Path:
    """Return the path prefix for the built-in V-gene database that ships with
    IgBLAST (``internal_data/<species>/<species>_V``).

    Raises ``FileNotFoundError`` if the database cannot be located.
    """
    igdata = _find_igdata()
    if igdata is None:
        raise FileNotFoundError(
            "Cannot find IgBLAST IGDATA directory.  Set the IGDATA environment variable or install IgBLAST via pixi."
        )

    db_prefix = igdata / "internal_data" / species / f"{species}_V"

    # IgBLAST v5 databases use .pdb; older v4 use .pin
    if not (db_prefix.with_suffix(".pin").exists() or db_prefix.with_suffix(".pdb").exists()):
        raise FileNotFoundError(f"Built-in V-gene database not found at {db_prefix}.  Check your IgBLAST installation.")
    logger.info("Using built-in V-gene database: %s", db_prefix)
    return db_prefix


def ensure_igblast_db(
    data_dir: Path,
    species: str = "human",
) -> Path:
    """Ensure a germline V-gene database is available for ``igblastp``.

    Strategy:
      1. If a user-built IMGT DB already exists in ``data_dir/igblast_db/``,
         use it.
      2. Otherwise fall back to the built-in NCBI ``internal_data`` database
         shipped with IgBLAST.

    Returns the database prefix path for ``-germline_db_V``.
    """
    # Check for a user-built IMGT DB
    db_dir = data_dir / "igblast_db"
    custom_prefix = db_dir / f"imgt_{species}_ig_v"
    if custom_prefix.with_suffix(".pdb").exists() or custom_prefix.with_suffix(".pin").exists():
        logger.info("Custom IMGT DB found at %s", custom_prefix)
        return custom_prefix

    # Use built-in
    return _get_builtin_db(species)


# ---------------------------------------------------------------------------
# IgBLAST execution
# ---------------------------------------------------------------------------


@dataclass
class IgBlastResult:
    """Parsed IgBLAST output for one antibody pair."""

    humanness_light: float = np.nan
    humanness_heavy: float = np.nan
    germline_light: str = ""
    germline_heavy: str = ""
    average_humanness: float = np.nan
    raw_output: str = ""


# ---------------------------------------------------------------------------
# Chain-type identification (for run-from-pdb)
# ---------------------------------------------------------------------------


@dataclass
class ChainTypeResult:
    """IgBLAST chain-type classification for a single chain."""

    chain_id: str
    chain_type: str = "unknown"  # "VH", "VL", or "unknown"
    top_v_gene: str = ""
    humanness: float = np.nan


def _classify_gene(gene_name: str) -> str:
    """Classify a germline V-gene name to a chain type.

    * ``IGHV*``  → ``"VH"``  (heavy)
    * ``IGKV*``  → ``"VL"``  (kappa light)
    * ``IGLV*``  → ``"VL"``  (lambda light)
    * anything else → ``"unknown"``
    """
    gene = gene_name.upper()
    if gene.startswith("IGHV"):
        return "VH"
    if gene.startswith("IGKV") or gene.startswith("IGLV"):
        return "VL"
    return "unknown"


def _parse_chain_identifications(text: str) -> list[ChainTypeResult]:
    """Parse IgBLAST output to identify chain types for all queries.

    Works with ``-outfmt 7`` (tabular with comment lines).  The
    rearrangement summary comment tells us the chain type directly, but
    as a fallback we also classify from the top germline V-gene name.
    """
    results: list[ChainTypeResult] = []
    current_query: Optional[str] = None
    current_top_gene: str = ""
    current_chain_type: str = "unknown"
    current_humanness: float = np.nan
    seen_hit = False

    for line in text.splitlines():
        # New query block
        if line.startswith("# Query:"):
            # Save previous query's result
            if current_query is not None:
                results.append(
                    ChainTypeResult(
                        chain_id=current_query,
                        chain_type=current_chain_type,
                        top_v_gene=current_top_gene,
                        humanness=current_humanness,
                    )
                )
            current_query = line.split("# Query:", 1)[1].strip()
            current_top_gene = ""
            current_chain_type = "unknown"
            current_humanness = np.nan
            seen_hit = False
            continue

        # Rearrangement summary data line (tab-separated, first non-comment
        # line after the "V-(D)-J rearrangement summary" header).
        # Typical: IGHV3-11*01\tN/A\tN/A\tVH\tNo\tIn-frame\tYes\t+
        if not line.startswith("#") and current_query is not None and not seen_hit and "\t" in line:
            parts = line.split("\t")
            if len(parts) >= 4:
                gene_name = parts[0].strip()
                chain_type_field = parts[3].strip().upper()
                if chain_type_field in ("VH", "VK", "VL"):
                    current_chain_type = "VH" if chain_type_field == "VH" else "VL"
                    current_top_gene = gene_name
                    seen_hit = True
                elif gene_name and not gene_name.startswith("query"):
                    # Fallback: classify from gene name
                    classified = _classify_gene(gene_name)
                    if classified != "unknown":
                        current_chain_type = classified
                        current_top_gene = gene_name
                        seen_hit = True

        # Humanness % identity (in outfmt 7, look for the "Total" summary)
        if line.startswith("Total") and current_query is not None:
            parts = line.split()
            if parts:
                try:
                    current_humanness = float(parts[-1])
                except ValueError:
                    pass

    # Save the last query
    if current_query is not None:
        results.append(
            ChainTypeResult(
                chain_id=current_query,
                chain_type=current_chain_type,
                top_v_gene=current_top_gene,
                humanness=current_humanness,
            )
        )

    return results


def identify_chain_types(
    sequences: dict[str, str],
    sample_id: str,
    *,
    db_prefix: Path | str,
    output_dir: Optional[Path] = None,
    num_threads: int = 4,
) -> list[ChainTypeResult]:
    """Identify antibody chain types (VH / VL) for sequences extracted from a
    PDB file by running IgBLAST.

    Parameters
    ----------
    sequences : dict[str, str]
        Mapping ``{chain_id: amino_acid_sequence}`` (e.g. from
        :func:`~medlp.structure.extract_all_sequences_from_pdb`).
    sample_id : str
        Identifier for logging and output filenames.
    db_prefix : Path | str
        Path prefix to the IgBLAST V-gene germline database.
    output_dir : Optional[Path]
        If given, raw IgBLAST output is written here.
    num_threads : int
        Thread count for ``igblastp``.

    Returns
    -------
    list[ChainTypeResult]
        One result per input chain.

    Raises
    ------
    FileNotFoundError
        If ``igblastp`` is not found on ``$PATH``.
    """
    igblastp = shutil.which("igblastp")
    if igblastp is None:
        raise FileNotFoundError("igblastp not found on $PATH. Install IgBLAST via pixi or set PATH.")

    igdata = _find_igdata()
    env = os.environ.copy()
    if igdata is not None:
        env["IGDATA"] = str(igdata)

    # Write all chains into one FASTA
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False, prefix=f"chainid_{sample_id}_") as fh:
        for chain_id, seq in sequences.items():
            fh.write(f">{chain_id}\n{seq}\n")
        tmp_fasta = Path(fh.name)

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        tmp_out = Path(tmp.name)

    try:
        cmd = [
            igblastp,
            "-germline_db_V",
            str(db_prefix),
            "-query",
            str(tmp_fasta),
            "-outfmt",
            "7",
            "-num_threads",
            str(num_threads),
            "-out",
            str(tmp_out),
        ]

        logger.info(
            "Running igblastp chain-type identification for %s (%d chains)",
            sample_id,
            len(sequences),
        )
        subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)

        raw = tmp_out.read_text()

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / f"{sample_id}.chain_id.txt").write_text(raw)

        results = _parse_chain_identifications(raw)

        # If outfmt 7 parsing yielded no results, fall back to outfmt 3
        if not results or all(r.chain_type == "unknown" for r in results):
            logger.info(
                "outfmt 7 parsing insufficient, retrying chain identification with outfmt 3 for %s",
                sample_id,
            )
            results = _identify_chains_outfmt3(
                tmp_fasta,
                db_prefix,
                env,
                num_threads,
                sample_id,
                output_dir,
            )
    finally:
        tmp_fasta.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)

    # Log a summary
    for r in results:
        humanness_str = f"{r.humanness:.1f}%" if not np.isnan(r.humanness) else "n/a (computed in IgBLAST step)"
        logger.info(
            "  chain %s → %s  (gene=%s  humanness=%s)",
            r.chain_id,
            r.chain_type,
            r.top_v_gene,
            humanness_str,
        )

    return results


def _identify_chains_outfmt3(
    fasta_path: Path,
    db_prefix: Path | str,
    env: dict[str, str],
    num_threads: int,
    sample_id: str,
    output_dir: Optional[Path],
) -> list[ChainTypeResult]:
    """Fallback: run igblastp with ``-outfmt 3`` and parse germline gene names
    to classify chain types."""
    igblastp = shutil.which("igblastp")
    if igblastp is None:
        return []

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        tmp_out = Path(tmp.name)

    try:
        cmd = [
            igblastp,
            "-germline_db_V",
            str(db_prefix),
            "-query",
            str(fasta_path),
            "-outfmt",
            "3",
            "-num_threads",
            str(num_threads),
            "-out",
            str(tmp_out),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
        raw = tmp_out.read_text()

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / f"{sample_id}.chain_id_fmt3.txt").write_text(raw)
    finally:
        tmp_out.unlink(missing_ok=True)

    # Parse: look for "Query= <name>" then next germline accession in
    # "Sequences producing significant alignments" or alignment subject lines.
    results: list[ChainTypeResult] = []
    current_query: Optional[str] = None
    current_gene: str = ""
    in_alignments_section = False

    for line in raw.splitlines():
        if line.startswith("Query="):
            # save previous
            if current_query is not None:
                ct = _classify_gene(current_gene) if current_gene else "unknown"
                results.append(
                    ChainTypeResult(
                        chain_id=current_query,
                        chain_type=ct,
                        top_v_gene=current_gene,
                    )
                )
            current_query = line.split("Query=", 1)[1].strip().split()[0]
            current_gene = ""
            in_alignments_section = False

        if "Sequences producing significant alignments" in line:
            in_alignments_section = True
            continue

        if in_alignments_section and current_query and not current_gene:
            # First alignment line: "  lcl|IGHV3-11*01 Homo sapiens ..."
            stripped = line.strip()
            if stripped and not stripped.startswith("**"):
                # Extract gene name after "lcl|"
                gene = stripped.split()[0]
                if "|" in gene:
                    gene = gene.split("|", 1)[1]
                current_gene = gene
                in_alignments_section = False

    # Save the last query
    if current_query is not None:
        ct = _classify_gene(current_gene) if current_gene else "unknown"
        results.append(
            ChainTypeResult(
                chain_id=current_query,
                chain_type=ct,
                top_v_gene=current_gene,
            )
        )

    return results


def select_vh_vl(
    chain_results: list[ChainTypeResult],
    sample_id: str,
) -> dict[str, str]:
    """Select the best VH and VL chains from identification results.

    Parameters
    ----------
    chain_results : list[ChainTypeResult]
        Results from :func:`identify_chain_types`.
    sample_id : str
        Used for warning messages when multiple chains of the same type are found.

    Returns
    -------
    dict[str, str]
        Mapping ``{original_chain_id: "VH" | "VL"}`` with at most two entries.
        If multiple chains of the same type are found, the one with the highest
        humanness score (or first encountered) is chosen.

    Raises
    ------
    ValueError
        If neither a VH nor a VL chain is found.
    """
    vh_candidates = [r for r in chain_results if r.chain_type == "VH"]
    vl_candidates = [r for r in chain_results if r.chain_type == "VL"]

    mapping: dict[str, str] = {}

    if vh_candidates:
        best_vh = max(
            vh_candidates,
            key=lambda r: r.humanness if not np.isnan(r.humanness) else -1,
        )
        mapping[best_vh.chain_id] = "VH"
        if len(vh_candidates) > 1:
            logger.warning(
                "%s: multiple VH chains found (%s) — selected chain %s",
                sample_id,
                ", ".join(r.chain_id for r in vh_candidates),
                best_vh.chain_id,
            )
    else:
        logger.warning("%s: no VH (heavy) chain identified by IgBLAST", sample_id)

    if vl_candidates:
        best_vl = max(
            vl_candidates,
            key=lambda r: r.humanness if not np.isnan(r.humanness) else -1,
        )
        mapping[best_vl.chain_id] = "VL"
        if len(vl_candidates) > 1:
            logger.warning(
                "%s: multiple VL chains found (%s) — selected chain %s",
                sample_id,
                ", ".join(r.chain_id for r in vl_candidates),
                best_vl.chain_id,
            )
    else:
        logger.warning("%s: no VL (light) chain identified by IgBLAST", sample_id)

    if not mapping:
        raise ValueError(
            f"{sample_id}: IgBLAST could not identify any VH or VL chains "
            f"in the PDB.  Chains tested: "
            f"{', '.join(r.chain_id for r in chain_results)}"
        )

    return mapping


def _parse_igblast_output(text: str) -> IgBlastResult:
    """Extract humanness scores and germline info from ``igblastp -outfmt 3`` output."""
    info: dict[str, object] = {
        "humanness_light": np.nan,
        "humanness_heavy": np.nan,
        "germline_light": "",
        "germline_heavy": "",
    }
    current_chain: Optional[str] = None

    lines = iter(text.splitlines())
    for line in lines:
        if line.startswith("Query="):
            if "_VL" in line:
                current_chain = "light"
            elif "_VH" in line:
                current_chain = "heavy"
        elif "Query_" in line and current_chain:
            try:
                next_line = next(lines, "").split()
                if len(next_line) > 3:
                    info[f"germline_{current_chain}"] = next_line[3]
            except StopIteration:
                pass
        elif line.startswith("Total") and current_chain:
            parts = line.split()
            if parts:
                try:
                    info[f"humanness_{current_chain}"] = float(parts[-1])
                except ValueError:
                    pass

    h_light = float(info["humanness_light"]) if not _is_nan(info["humanness_light"]) else np.nan
    h_heavy = float(info["humanness_heavy"]) if not _is_nan(info["humanness_heavy"]) else np.nan
    avg = float(np.nanmean([h_light, h_heavy]))

    return IgBlastResult(
        humanness_light=h_light,
        humanness_heavy=h_heavy,
        germline_light=str(info["germline_light"]),
        germline_heavy=str(info["germline_heavy"]),
        average_humanness=avg,
        raw_output=text,
    )


def _is_nan(value: object) -> bool:
    try:
        return np.isnan(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def run_igblast(
    fasta_path: Path,
    *,
    db_prefix: Path | str,
    num_alignments: int = 5,
    evalue: float = 1.0,
    num_threads: int = 4,
    output_dir: Optional[Path] = None,
) -> IgBlastResult:
    """Run ``igblastp`` on *fasta_path* and return parsed results.

    Parameters
    ----------
    fasta_path : Path
        Path to a FASTA file containing one VH + VL pair.
    db_prefix : Path | str
        Path prefix for the germline V-gene database (``-germline_db_V``).
    num_alignments : int
        Number of alignments to report.
    evalue : float
        E-value threshold.
    num_threads : int
        Threads for igblastp.
    output_dir : Optional[Path]
        If given, the raw text output is also written here.

    Returns
    -------
    IgBlastResult
        Parsed IgBLAST results including humanness scores and germline info.

    Raises
    ------
    FileNotFoundError
        If ``igblastp`` is not found on ``$PATH``.
    """
    igblastp = shutil.which("igblastp")
    if igblastp is None:
        raise FileNotFoundError("igblastp not found on $PATH. Install IgBLAST via pixi or set PATH.")

    # IgBLAST requires IGDATA to find auxiliary data (internal_data/, optional_file/)
    igdata = _find_igdata()
    env = os.environ.copy()
    if igdata is not None:
        env["IGDATA"] = str(igdata)
        logger.debug("IGDATA set to %s", igdata)
    else:
        logger.warning("IGDATA directory not found — igblastp may fail to locate internal auxiliary data.")

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        tmp_out = Path(tmp.name)

    cmd = [
        igblastp,
        "-germline_db_V",
        str(db_prefix),
        "-query",
        str(fasta_path),
        "-num_alignments_V",
        str(num_alignments),
        "-outfmt",
        "3",
        "-out",
        str(tmp_out),
        "-num_threads",
        str(num_threads),
        "-evalue",
        str(evalue),
    ]

    logger.info("Running igblastp on %s", fasta_path.name)
    subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)

    raw = tmp_out.read_text()
    tmp_out.unlink(missing_ok=True)

    result = _parse_igblast_output(raw)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = fasta_path.stem
        (output_dir / f"{stem}.igblast.txt").write_text(raw)

    return result
