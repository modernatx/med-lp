"""3D structure generation — ImmuneBuilder (ABodyBuilder2) or MOE fallback.

Default: uses ImmuneBuilder (open source, GPU-accelerated when available).
If ``--moe-path`` is provided and ``--use-moe-structure`` is set, MOE is
used instead.

Also provides utilities for extracting amino-acid sequences from existing
PDB files (used in the ``run-from-pdb`` input mode).
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional

from Bio import SeqIO

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PDB sequence extraction (for run-from-pdb mode)
# ---------------------------------------------------------------------------

# Standard 3-letter → 1-letter amino-acid mapping
_AA3TO1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    # Non-standard but common
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
}


def extract_sequences_from_pdb(pdb_path: Path) -> dict[str, str]:
    """Extract amino-acid sequences from chain L (light) and chain H (heavy).

    Parameters
    ----------
    pdb_path : Path
        Path to a PDB file containing (at least) chains ``L`` and ``H``.

    Returns
    -------
    dict[str, str]
        Dict mapping ``"{stem}_VL"`` → light sequence, ``"{stem}_VH"`` → heavy
        sequence, where *stem* is the PDB filename without extension.

    Raises
    ------
    ValueError
        If the PDB does not contain both chain L and chain H.
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("ab", str(pdb_path))

    chain_seqs: dict[str, str] = {}
    for model in structure:
        for chain in model:
            residues = []
            for residue in chain:
                resname = residue.get_resname().strip()
                if resname in _AA3TO1:
                    residues.append(_AA3TO1[resname])
            if residues:
                chain_seqs[chain.id] = "".join(residues)
        break  # only process the first model

    stem = pdb_path.stem

    if "L" not in chain_seqs and "H" not in chain_seqs:
        raise ValueError(
            f"PDB {pdb_path.name} does not contain chain L or chain H.  "
            "Ensure the PDB uses standard antibody chain IDs (L for light, H for heavy)."
        )

    result: dict[str, str] = {}
    if "L" in chain_seqs:
        result[f"{stem}_VL"] = chain_seqs["L"]
    if "H" in chain_seqs:
        result[f"{stem}_VH"] = chain_seqs["H"]

    return result


def extract_all_sequences_from_pdb(pdb_path: Path) -> dict[str, str]:
    """Extract amino-acid sequences from **all** chains in a PDB file.

    Unlike :func:`extract_sequences_from_pdb`, this function does **not**
    require chains to be labelled ``L`` / ``H``.  It returns a mapping of
    ``{chain_id: sequence}`` for every chain that contains at least one
    standard amino acid.

    Parameters
    ----------
    pdb_path : Path
        Path to a PDB file.

    Returns
    -------
    dict[str, str]
        Mapping from chain-ID strings (e.g. ``"A"``, ``"B"``) to amino-acid
        sequences.  Only the first MODEL is processed.

    Raises
    ------
    ValueError
        If the PDB contains no chains with standard amino-acid residues.
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("ab", str(pdb_path))

    chain_seqs: dict[str, str] = {}
    for model in structure:
        for chain in model:
            residues: list[str] = []
            for residue in chain:
                resname = residue.get_resname().strip()
                if resname in _AA3TO1:
                    residues.append(_AA3TO1[resname])
            if residues:
                chain_seqs[chain.id] = "".join(residues)
        break  # only first model

    if not chain_seqs:
        raise ValueError(f"PDB {pdb_path.name} does not contain any chains with standard amino-acid residues.")

    return chain_seqs


def validate_pdb_directory(
    pdb_dir: Path,
    *,
    require_lh: bool = False,
) -> list[tuple[str, dict[str, str], Path]]:
    """Scan *pdb_dir* for ``.pdb`` files and extract sequences from each.

    Parameters
    ----------
    pdb_dir : Path
        Directory containing ``.pdb`` files.
    require_lh : bool
        If ``True``, use the legacy :func:`extract_sequences_from_pdb` which
        requires chains labelled ``L`` (light) and ``H`` (heavy).
        If ``False`` (default for ``run-from-pdb``), use
        :func:`extract_all_sequences_from_pdb` which extracts **all** chains
        and leaves chain-type identification to IgBLAST.

    Returns
    -------
    list[tuple[str, dict[str, str], Path]]
        List of ``(sample_id, sequences_dict, pdb_path)`` tuples.
        When *require_lh* is ``False``, keys are raw chain IDs;
        when ``True``, keys follow the ``"{stem}_VL"`` / ``"{stem}_VH"`` convention.

    Raises
    ------
    FileNotFoundError
        If no ``.pdb`` files are found.
    """
    pdb_files = sorted(pdb_dir.glob("*.pdb"))
    if not pdb_files:
        raise FileNotFoundError(f"No .pdb files found in {pdb_dir}")

    extractor = extract_sequences_from_pdb if require_lh else extract_all_sequences_from_pdb

    results: list[tuple[str, dict[str, str], Path]] = []
    for pdb_path in pdb_files:
        sample_id = pdb_path.stem
        try:
            sequences = extractor(pdb_path)
            results.append((sample_id, sequences, pdb_path))
            logger.info("PDB %s: extracted %d chain(s)", pdb_path.name, len(sequences))
        except Exception as exc:
            logger.warning("Skipping %s: %s", pdb_path.name, exc)

    return results


# ---------------------------------------------------------------------------
# ImmuneBuilder (default)
# ---------------------------------------------------------------------------


def build_structure_immunebuilder(
    fasta_path: Path,
    output_dir: Path,
    sample_id: str,
) -> Path:
    """Generate a PDB structure with ABodyBuilder2 from *ImmuneBuilder*.

    Parameters
    ----------
    fasta_path : Path
        FASTA with VL and VH chains (names ending ``_VL`` / ``_VH``).
    output_dir : Path
        Directory to write the output PDB.
    sample_id : str
        Sample identifier used in the output filename.

    Returns
    -------
    Path
        Path to the generated PDB file.

    Raises
    ------
    ImportError
        If ImmuneBuilder is not installed.
    RuntimeError
        If the ImmuneBuilder model weights are missing or failed to download
        from Zenodo on first use.
    ValueError
        If the FASTA does not contain both ``_VL`` and ``_VH`` sequences, or
        if ImmuneBuilder cannot build the structure with either the original
        or swapped chain assignment.
    Exception
        Any exception raised by ImmuneBuilder that is unrelated to chain
        recognition (i.e. does not contain ``"not recognised as"``) is
        re-raised as-is.
    """
    try:
        from ImmuneBuilder import ABodyBuilder2  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "ImmuneBuilder is not installed.  Install via:\n"
            "  pixi install          (default env includes ImmuneBuilder)\n"
            "or:\n"
            "  pip install medlp[structure]"
        ) from exc

    records = list(SeqIO.parse(str(fasta_path), "fasta"))
    light_seq: Optional[str] = None
    heavy_seq: Optional[str] = None
    for rec in records:
        if rec.id.endswith("_VL"):
            light_seq = str(rec.seq)
        elif rec.id.endswith("_VH"):
            heavy_seq = str(rec.seq)

    if light_seq is None or heavy_seq is None:
        raise ValueError(f"FASTA {fasta_path} must contain both _VL and _VH sequences.")

    logger.info("Running ABodyBuilder2 for sample %s …", sample_id)
    builder = ABodyBuilder2()
    if not builder.models:
        raise RuntimeError(
            "ImmuneBuilder model weights are missing or failed to download.\n"
            "The 4 antibody model files (~674 MB total) are stored inside the pixi env "
            "and must be downloaded from Zenodo on first use.\n\n"
            "Fix options:\n"
            "  1. On a machine with internet access, run:\n"
            "       pixi run download-weights\n"
            "  2. Copy pre-downloaded weights from another installation:\n"
            "       cp <old_env>/lib/python3.12/site-packages/ImmuneBuilder/trained_model/antibody_model_* \\\n"
            "          <new_env>/lib/python3.12/site-packages/ImmuneBuilder/trained_model/\n"
            "  3. Use MOE for structure prediction instead:\n"
            "       medlp run --use-moe-structure --moe-path /path/to/moebatch ..."
        )

    # Try the original VL/VH assignment first; if ImmuneBuilder rejects it
    # (e.g. because the input FASTA labels are swapped), try the reverse.
    try:
        antibody = builder.predict({"L": light_seq, "H": heavy_seq})
    except Exception as first_err:
        first_msg = str(first_err)
        if "not recognised as" not in first_msg:
            raise
        logger.warning(
            "ImmuneBuilder rejected original L/H assignment for %s (%s); retrying with swapped chains …",
            sample_id,
            first_msg,
        )
        try:
            antibody = builder.predict({"L": heavy_seq, "H": light_seq})
            logger.info(
                "Chain swap succeeded for %s — input _VL/_VH labels were swapped.",
                sample_id,
            )
        except Exception as second_err:
            # Neither assignment works — raise a clear combined error
            raise ValueError(
                f"ImmuneBuilder could not build {sample_id}: "
                f"original assignment failed ({first_msg}), "
                f"swapped assignment also failed ({second_err}).  "
                f"Check that the input contains a valid VL + VH pair."
            ) from second_err

    output_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = output_dir / f"{sample_id}.pdb"
    antibody.save(str(pdb_path))
    logger.info("Structure saved to %s", pdb_path)
    return pdb_path


# ---------------------------------------------------------------------------
# MOE fallback
# ---------------------------------------------------------------------------


def build_structure_moe(
    fasta_path: Path,
    output_dir: Path,
    sample_id: str,
    moe_path: str,
    svl_protocol: Optional[Path] = None,
) -> Path:
    """Generate a PDB structure using MOE ``moebatch`` via an SVL protocol.

    Calls the ``structural_descriptors`` SVL function, which both generates
    the 3D structure **and** computes descriptors in a single MOE session.

    Parameters
    ----------
    fasta_path : Path
        Path to the FASTA file containing VL and VH sequences.
    output_dir : Path
        Working directory for MOE; output PDB is written here.  Created if
        absent.
    sample_id : str
        Sample identifier used in log messages.
    moe_path : str
        Path to the MOE ``moebatch`` executable.
    svl_protocol : Optional[Path]
        Path to the SVL script implementing ``structural_descriptors``.
        Defaults to ``None``; raises :exc:`ValueError` if not provided.

    Returns
    -------
    Path
        Path to the first ``.pdb`` file found in *output_dir* after MOE
        completes.

    Raises
    ------
    ValueError
        If *svl_protocol* is ``None``.
    RuntimeError
        If ``moebatch`` exits with a non-zero return code.
    FileNotFoundError
        If MOE does not produce any ``.pdb`` file in *output_dir*.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if svl_protocol is None:
        raise ValueError("MOE SVL protocol file must be provided for structure generation.")

    cmd = [
        moe_path,
        "-profile",
        "bio",
        "-load",
        str(svl_protocol),
        "-exec",
        f"structural_descriptors [in_file: '{fasta_path}']",
    ]
    logger.info("Running MOE moebatch for sample %s …", sample_id)
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(output_dir))
    if result.returncode != 0:
        logger.error("MOE failed: %s", result.stderr)
        raise RuntimeError(f"MOE moebatch failed for {sample_id}: {result.stderr}")

    # MOE writes *.pdb in the working directory
    pdbs = list(output_dir.glob("*.pdb"))
    if not pdbs:
        raise FileNotFoundError(f"MOE did not produce a PDB file for {sample_id}")
    return pdbs[0]


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def build_structure(
    fasta_path: Path,
    output_dir: Path,
    sample_id: str,
    *,
    moe_path: Optional[str] = None,
    use_moe: bool = False,
    svl_protocol: Optional[Path] = None,
) -> Path:
    """Build a 3D antibody structure, dispatching to ImmuneBuilder or MOE.

    Uses ImmuneBuilder (:func:`build_structure_immunebuilder`) by default.
    Delegates to MOE (:func:`build_structure_moe`) when *use_moe* is ``True``
    **and** *moe_path* is provided.

    Parameters
    ----------
    fasta_path : Path
        FASTA file with VL (``_VL`` suffix) and VH (``_VH`` suffix) sequences.
    output_dir : Path
        Directory in which to write the generated PDB file.
    sample_id : str
        Sample identifier used for output filename and log messages.
    moe_path : Optional[str]
        Path to the MOE ``moebatch`` executable.  Required when *use_moe* is
        ``True``.
    use_moe : bool
        If ``True`` and *moe_path* is set, use MOE instead of ImmuneBuilder.
        Defaults to ``False``.
    svl_protocol : Optional[Path]
        Path to the SVL script passed to MOE.  Required when *use_moe* is
        ``True``.

    Returns
    -------
    Path
        Path to the generated PDB file.
    """
    if use_moe and moe_path:
        return build_structure_moe(fasta_path, output_dir, sample_id, moe_path, svl_protocol)
    return build_structure_immunebuilder(fasta_path, output_dir, sample_id)
