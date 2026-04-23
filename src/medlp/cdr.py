"""CDR annotation — ANARCI (open-source default) or MOE fallback.

Annotates antibody sequences with CDR1, CDR2, CDR3 boundaries using
a configurable numbering scheme (default: Chothia) via ANARCI.

Supported schemes: chothia, imgt, kabat, martin.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CDR definitions per numbering scheme
# ---------------------------------------------------------------------------
# Each scheme maps CDR name → (start, end) in that scheme's residue numbering.

ANARCI_SCHEMES = ("chothia", "imgt", "kabat", "martin")

_CDR_DEFS: dict[str, dict[str, dict[str, tuple[int, int]]]] = {
    "chothia": {
        "heavy": {"CDR1": (26, 32), "CDR2": (52, 56), "CDR3": (95, 102)},
        "light": {"CDR1": (24, 34), "CDR2": (50, 56), "CDR3": (89, 97)},
    },
    "imgt": {
        "heavy": {"CDR1": (27, 38), "CDR2": (56, 65), "CDR3": (105, 117)},
        "light": {"CDR1": (27, 38), "CDR2": (56, 65), "CDR3": (105, 117)},
    },
    "kabat": {
        "heavy": {"CDR1": (31, 35), "CDR2": (50, 65), "CDR3": (95, 102)},
        "light": {"CDR1": (24, 34), "CDR2": (50, 56), "CDR3": (89, 97)},
    },
    "martin": {
        "heavy": {"CDR1": (26, 35), "CDR2": (50, 58), "CDR3": (95, 102)},
        "light": {"CDR1": (24, 34), "CDR2": (50, 56), "CDR3": (89, 97)},
    },
}

# Legacy aliases (kept for backwards compatibility)
_CHOTHIA_CDR_HEAVY = _CDR_DEFS["chothia"]["heavy"]
_CHOTHIA_CDR_LIGHT = _CDR_DEFS["chothia"]["light"]


@dataclass
class CDRAnnotation:
    """CDR annotations for a single chain."""

    chain_name: str  # e.g. "sampleA_VL"
    chain_type: str  # "light" or "heavy"
    CDR1: str = ""
    CDR2: str = ""
    CDR3: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "Name": self.chain_name,
            "CDR1": self.CDR1,
            "CDR2": self.CDR2,
            "CDR3": self.CDR3,
        }


@dataclass
class PairCDRAnnotation:
    """CDR annotations for an antibody pair (VL + VH)."""

    light: Optional[CDRAnnotation] = None
    heavy: Optional[CDRAnnotation] = None


# ---------------------------------------------------------------------------
# ANARCI-based CDR extraction (default)
# ---------------------------------------------------------------------------


def _run_anarci_sequence(name: str, sequence: str, scheme: str = "chothia") -> dict[int, str]:
    """Run ANARCI on a single sequence and return a position-to-residue mapping.

    Parameters
    ----------
    name : str
        Sequence identifier used only for warning messages.
    sequence : str
        Single-letter amino-acid sequence to number.
    scheme : str
        ANARCI numbering scheme (``"chothia"``, ``"imgt"``, ``"kabat"``, or
        ``"martin"``).  Defaults to ``"chothia"``.

    Returns
    -------
    dict[int, str]
        Mapping from integer residue position (in the requested scheme) to
        single-letter amino acid.  Gap positions (``"-"``) are excluded.
        Returns an empty dict if ANARCI cannot number the sequence.

    Raises
    ------
    ImportError
        If the ``anarci`` package is not installed or HMMER is not on PATH.
    """
    try:
        from anarci import number as anarci_number  # type: ignore[import-untyped]
    except ImportError:
        raise ImportError(
            "ANARCI is not installed.  Install it via:\n"
            "  pip install anarci\n"
            "ANARCI also requires HMMER (hmmer) to be on PATH."
        )

    results = anarci_number(sequence, scheme=scheme)
    if results is None:
        logger.warning("ANARCI could not number sequence %s", name)
        return {}

    numbered, chain_type_info = results
    if numbered is None:
        return {}

    # numbered is a list of ((position_number, insertion_code), amino_acid) tuples
    pos_map: dict[int, str] = {}
    for (pos, ins), aa in numbered:
        if aa != "-":
            pos_map[pos] = aa
    return pos_map


def _extract_cdr(pos_map: dict[int, str], start: int, end: int) -> str:
    """Extract CDR sequence from a position map given a scheme-specific residue range.

    Parameters
    ----------
    pos_map : dict[int, str]
        Mapping from integer residue position to single-letter amino acid,
        as returned by :func:`_run_anarci_sequence`.
    start : int
        Start residue position of the CDR (inclusive).
    end : int
        End residue position of the CDR (inclusive).

    Returns
    -------
    str
        Concatenated single-letter amino-acid sequence for the CDR region.
        Returns an empty string if no residues fall within [start, end].
    """
    cdr_residues = []
    for pos in sorted(pos_map.keys()):
        if start <= pos <= end:
            cdr_residues.append(pos_map[pos])
    return "".join(cdr_residues)


def annotate_cdrs_anarci(
    sample_id: str,
    sequences: dict[str, str],
    scheme: str = "chothia",
) -> PairCDRAnnotation:
    """Annotate CDRs for VH and VL sequences using ANARCI.

    Parameters
    ----------
    sample_id : str
        Sample base name (e.g. ``"antibodyA"``).  Used to look up chain keys
        ``"{sample_id}_VL"`` and ``"{sample_id}_VH"`` in *sequences*.
    sequences : dict[str, str]
        Mapping of sequence names to single-letter amino-acid strings.
        Keys must follow the convention ``"{sample_id}_VL"`` (light chain)
        and ``"{sample_id}_VH"`` (heavy chain).  Missing chains are silently
        skipped; the corresponding field on the returned object is ``None``.
    scheme : str
        ANARCI antibody numbering scheme.  Must be one of ``"chothia"``
        (default), ``"imgt"``, ``"kabat"``, or ``"martin"``.

    Returns
    -------
    PairCDRAnnotation
        CDR annotations for the light chain (``pair.light``) and heavy chain
        (``pair.heavy``).  A chain field is ``None`` if the corresponding
        sequence key was absent in *sequences*.  If ANARCI fails to number a
        sequence, the corresponding :class:`CDRAnnotation` is returned with
        empty CDR strings rather than raising.

    Raises
    ------
    ValueError
        If *scheme* is not one of the supported ANARCI schemes.
    """
    scheme = scheme.lower()
    if scheme not in _CDR_DEFS:
        raise ValueError(f"Unknown numbering scheme '{scheme}'. Choose from: {', '.join(ANARCI_SCHEMES)}")

    cdr_heavy = _CDR_DEFS[scheme]["heavy"]
    cdr_light = _CDR_DEFS[scheme]["light"]

    result = PairCDRAnnotation()

    vl_name = f"{sample_id}_VL"
    vh_name = f"{sample_id}_VH"

    if vl_name in sequences:
        pos_map = _run_anarci_sequence(vl_name, sequences[vl_name], scheme=scheme)
        if pos_map:
            ann = CDRAnnotation(chain_name=vl_name, chain_type="light")
            for cdr_name, (start, end) in cdr_light.items():
                setattr(ann, cdr_name, _extract_cdr(pos_map, start, end))
            result.light = ann
        else:
            # Fallback: empty annotation
            result.light = CDRAnnotation(chain_name=vl_name, chain_type="light")

    if vh_name in sequences:
        pos_map = _run_anarci_sequence(vh_name, sequences[vh_name], scheme=scheme)
        if pos_map:
            ann = CDRAnnotation(chain_name=vh_name, chain_type="heavy")
            for cdr_name, (start, end) in cdr_heavy.items():
                setattr(ann, cdr_name, _extract_cdr(pos_map, start, end))
            result.heavy = ann
        else:
            result.heavy = CDRAnnotation(chain_name=vh_name, chain_type="heavy")

    return result


# ---------------------------------------------------------------------------
# MOE-based CDR extraction (optional)
# ---------------------------------------------------------------------------


def annotate_cdrs_moe(
    fasta_path: Path,
    sample_id: str,
    moe_path: str,
    svl_protocol: Path,
    output_dir: Path,
) -> PairCDRAnnotation:
    """Annotate CDRs using MOE ``moebatch`` via an SVL protocol.

    Runs ``moebatch`` with the supplied SVL protocol and parses the resulting
    CSV file written to *output_dir*.

    Parameters
    ----------
    fasta_path : Path
        Path to the FASTA file containing VL and VH sequences for *sample_id*.
    sample_id : str
        Sample identifier passed to the SVL ``sequence_annotations`` function.
    moe_path : str
        Path to the MOE ``moebatch`` executable.
    svl_protocol : Path
        Path to the SVL script that implements the ``sequence_annotations``
        function (typically ``sequence_annotations.svl``).
    output_dir : Path
        Directory where MOE writes its CSV output.  Created if absent.

    Returns
    -------
    PairCDRAnnotation
        Light and heavy chain CDR annotations parsed from the MOE CSV output.

    Raises
    ------
    RuntimeError
        If ``moebatch`` exits with a non-zero return code.
    FileNotFoundError
        If MOE does not produce any CSV file in *output_dir*.
    KeyError
        If the MOE CSV lacks the expected ``Name`` column.
    """
    import pandas as pd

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
        logger.error("MOE CDR annotation failed: %s", result.stderr)
        raise RuntimeError(f"MOE CDR annotation failed for {sample_id}")

    # Parse the CSV output — look specifically for MOE-produced CSV files
    # (avoid picking up checkpoint CSVs from prior runs)
    csvs = sorted(output_dir.glob("*.csv"))
    # Prefer the CDR annotations file if it exists
    moe_csv = None
    for csv_path in csvs:
        if "cdr_annotations" in csv_path.name:
            moe_csv = csv_path
            break
    if moe_csv is None:
        # Fall back to any CSV that isn't our checkpoint file
        for csv_path in csvs:
            if not csv_path.name.endswith(".cdr.csv"):
                moe_csv = csv_path
                break
    if moe_csv is None:
        raise FileNotFoundError(f"MOE did not produce CDR CSV for {sample_id}")

    df = pd.read_csv(moe_csv)
    df.columns = df.columns.str.strip()

    # Find the name column (MOE may output 'Name' or 'name')
    name_col = None
    for col in df.columns:
        if col.lower() == "name":
            name_col = col
            break
    if name_col is None:
        raise KeyError(f"MOE CDR CSV missing 'Name' column. Columns found: {list(df.columns)}. File: {moe_csv}")

    pair = PairCDRAnnotation()
    for _, row in df.iterrows():
        name = str(row[name_col]).strip()
        ann = CDRAnnotation(
            chain_name=name,
            chain_type="light" if name.endswith("_VL") else "heavy",
            CDR1=str(row.get("CDR1", "")).strip(),
            CDR2=str(row.get("CDR2", "")).strip(),
            CDR3=str(row.get("CDR3", "")).strip(),
        )
        if ann.chain_type == "light":
            pair.light = ann
        else:
            pair.heavy = ann

    return pair


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def annotate_cdrs(
    sample_id: str,
    sequences: dict[str, str],
    *,
    moe_path: Optional[str] = None,
    svl_protocol: Optional[Path] = None,
    fasta_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    use_moe: bool = False,
    scheme: str = "chothia",
) -> PairCDRAnnotation:
    """Annotate CDRs, dispatching to ANARCI (default) or MOE.

    When *use_moe* is ``True`` **and** all of *moe_path*, *svl_protocol*,
    *fasta_path*, and *output_dir* are provided, MOE is used via
    :func:`annotate_cdrs_moe`.  Otherwise ANARCI is used via
    :func:`annotate_cdrs_anarci`.

    After annotation, the result is always written to a checkpoint CSV via
    :func:`save_cdr_csv` if *output_dir* is provided.

    Parameters
    ----------
    sample_id : str
        Sample base name (e.g. ``"antibodyA"``).
    sequences : dict[str, str]
        Mapping of sequence names to single-letter amino-acid strings.
        Required by the ANARCI path; unused by the MOE path.
    moe_path : Optional[str]
        Path to the MOE ``moebatch`` executable.  Required for MOE path.
    svl_protocol : Optional[Path]
        Path to the SVL ``sequence_annotations`` script.  Required for MOE path.
    fasta_path : Optional[Path]
        Path to the FASTA input file.  Required for MOE path.
    output_dir : Optional[Path]
        Directory for checkpoint CSV output (and MOE working directory).
        If ``None``, no CSV is written.
    use_moe : bool
        Request MOE-based annotation.  Falls back to ANARCI if any required
        MOE argument is ``None``.  Defaults to ``False``.
    scheme : str
        ANARCI numbering scheme (``"chothia"``, ``"imgt"``, ``"kabat"``,
        ``"martin"``).  Ignored when MOE is used.  Defaults to ``"chothia"``.

    Returns
    -------
    PairCDRAnnotation
        CDR annotations for light and heavy chains.
    """
    if use_moe and moe_path and svl_protocol and fasta_path and output_dir:
        result = annotate_cdrs_moe(fasta_path, sample_id, moe_path, svl_protocol, output_dir)
    else:
        result = annotate_cdrs_anarci(sample_id, sequences, scheme=scheme)

    # Write CDR CSV for checkpoint support
    if output_dir is not None:
        save_cdr_csv(result, sample_id, output_dir)

    return result


def save_cdr_csv(pair: PairCDRAnnotation, sample_id: str, output_dir: Path) -> Path:
    """Persist CDR annotations to a CSV file for checkpoint recovery.

    Writes one row per chain (light and/or heavy) with columns
    ``chain_name``, ``chain_type``, ``CDR1``, ``CDR2``, ``CDR3``.
    Chains whose field on *pair* is ``None`` are omitted.

    Parameters
    ----------
    pair : PairCDRAnnotation
        CDR annotations to serialise.
    sample_id : str
        Sample identifier; used to name the output file
        ``"{sample_id}.cdr.csv"``.
    output_dir : Path
        Directory in which to write the CSV.  Created if absent.

    Returns
    -------
    Path
        Absolute path to the written CSV file.
    """
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{sample_id}.cdr.csv"

    rows: list[dict[str, str]] = []
    for chain_type, chain_obj in (("light", pair.light), ("heavy", pair.heavy)):
        if chain_obj is not None:
            rows.append(
                {
                    "chain_name": chain_obj.chain_name,
                    "chain_type": chain_type,
                    "CDR1": chain_obj.CDR1,
                    "CDR2": chain_obj.CDR2,
                    "CDR3": chain_obj.CDR3,
                }
            )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path
