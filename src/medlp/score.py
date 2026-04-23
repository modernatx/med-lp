"""Antibody scoring engine.

Integrates results from all analysis tools (structural descriptors, CDR
annotations, IgBLAST humanness, TANGO aggregation, NetMHCII immunogenicity)
to produce a comprehensive scored profile for each antibody.

This is a faithful reimplementation of the original ``score_antibodies.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from medlp.cdr import PairCDRAnnotation
from medlp.descriptors import StructuralDescriptors
from medlp.igblast import IgBlastResult
from medlp.netmhcii import NetMHCIIResult
from medlp.tango import TangoResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chemical-liability penalties (exact match from original pipeline)
# ---------------------------------------------------------------------------

_PENALTIES = {
    "glycosylation": 10,
    "deamidation_high": 8,
    "deamidation_medium": 4,
    "deamidation_low": 2,
    "unpaired_cysteine": 10,
    "oxidation_methionine": 8,
    "oxidation_tryptophan": 4,
    "fragmentation": 2,
}


def _get_residue_positions(seq: str, cdr_seq: str) -> list[int]:
    """Return 0-based residue positions of *cdr_seq* within *seq*."""
    start = seq.find(cdr_seq)
    if start == -1:
        return []
    return list(range(start, start + len(cdr_seq)))


def _assign_penalty(
    sequence: str,
    cdr_info: dict[str, list[int]],
    chain: str,
) -> int:
    """Assign chemical-liability penalty for a single chain.

    Faithfully reproduces the positional CDR multiplier logic from the
    original ``score_antibodies.py``.
    """
    total_penalty = 0
    cys_num = sequence.count("C")

    # Vernier zones: first two and last two residues of each CDR
    vernier_zones: set[int] = set()
    for positions in cdr_info.values():
        if positions:
            vernier_zones.update({positions[0], positions[0] + 1, positions[-1], positions[-1] - 1})

    for i, aa in enumerate(sequence):
        penalty = 0

        # --- Glycosylation & deamidation (N-linked) -------------------------
        if aa == "N" and i < len(sequence) - 2:
            next_aa = sequence[i + 1]
            next_next_aa = sequence[i + 2]
            if next_next_aa in "ST" and next_aa != "P":
                penalty += _PENALTIES["glycosylation"]
            if next_aa in "GSH":
                penalty += _PENALTIES["deamidation_high"]
            elif next_aa in "NT":
                penalty += _PENALTIES["deamidation_medium"]
            else:
                penalty += _PENALTIES["deamidation_low"]

        # --- Unpaired cysteine -----------------------------------------------
        if chain == "light" and aa == "C" and cys_num % 2 == 1:
            if i < 21 or (22 < i < 86) or i > 91:
                penalty += _PENALTIES["unpaired_cysteine"]
        if chain == "heavy" and aa == "C" and cys_num % 2 == 1:
            if i < 19 or (21 < i < 93) or i > 97:
                penalty += _PENALTIES["unpaired_cysteine"]

        # --- Oxidation -------------------------------------------------------
        if aa == "M":
            penalty += _PENALTIES["oxidation_methionine"]
        if aa == "W":
            penalty += _PENALTIES["oxidation_tryptophan"]

        # --- Fragmentation (DP, KT) -----------------------------------------
        if aa == "D" and i < len(sequence) - 1 and sequence[i + 1] == "P":
            penalty += _PENALTIES["fragmentation"]
        if aa == "K" and i < len(sequence) - 1 and sequence[i + 1] == "T":
            penalty += _PENALTIES["fragmentation"]

        # --- CDR positional multipliers --------------------------------------
        if any(i in positions for positions in cdr_info.values()):
            if chain == "light":
                if i in cdr_info.get("CDR1", []) or i in cdr_info.get("CDR2", []):
                    penalty *= 2
                    if i not in vernier_zones:
                        penalty *= 2
                elif i in cdr_info.get("CDR3", []):
                    penalty *= 4
                    if i not in vernier_zones:
                        penalty *= 2
            elif chain == "heavy":
                if i in cdr_info.get("CDR1", []):
                    penalty *= 2
                    if i not in vernier_zones:
                        penalty *= 2
                elif i in cdr_info.get("CDR2", []) or i in cdr_info.get("CDR3", []):
                    penalty *= 4
                    if i not in vernier_zones:
                        penalty *= 2

        total_penalty += penalty

    return total_penalty


# ---------------------------------------------------------------------------
# Immunogenicity calculation (from original pipeline)
# ---------------------------------------------------------------------------


def _calculate_immunogenicity(
    netmhcii_result: NetMHCIIResult,
    sequences: dict[str, str],
    sample_id: str,
) -> dict[str, float]:
    """Calculate immunogenicity scores from filtered NetMHCII results."""
    result = {
        "light_immuno": 0.0,
        "heavy_immuno": 0.0,
        "total_immuno": 0.0,
    }

    df = netmhcii_result.filtered_df
    if df.empty:
        return result

    # Compute core peptide start/end positions
    immuno_data = df.copy()
    immuno_data["core_start"] = immuno_data.apply(
        lambda row: str(row["peptide"]).find(str(row["core_peptide"])) + int(row["start"]),
        axis=1,
    )
    immuno_data["core_end"] = immuno_data.apply(
        lambda row: row["core_start"] + len(str(row["core_peptide"])) - 1,
        axis=1,
    )

    # Filter: keep core peptides that appear in ≥2 alleles
    core_counts = immuno_data.groupby("core_peptide")["allele"].nunique()
    immuno_data = immuno_data[immuno_data["core_peptide"].isin(core_counts[core_counts >= 2].index)]

    if immuno_data.empty:
        return result

    # Split VH / VL
    frame_vh = immuno_data[immuno_data["sequence_name"].str.endswith("_VH")]
    frame_vl = immuno_data[immuno_data["sequence_name"].str.endswith("_VL")]

    def _get_range(frame: pd.DataFrame) -> set[int]:
        if frame.empty:
            return set()
        return set(
            np.concatenate([np.arange(row["core_start"], row["core_end"] + 1) for _, row in frame.iterrows()]).astype(
                int
            )
        )

    range_vh = _get_range(frame_vh)
    range_vl = _get_range(frame_vl)

    # Sequence lengths
    vh_name = f"{sample_id}_VH"
    vl_name = f"{sample_id}_VL"
    seq_vh_len = len(sequences.get(vh_name, ""))
    seq_vl_len = len(sequences.get(vl_name, ""))

    # If sequence lengths can be inferred from the data, use those
    if seq_vh_len == 0 and not frame_vh.empty:
        seq_vh_len = frame_vh["sequence"].str.len().values[0]
    if seq_vl_len == 0 and not frame_vl.empty:
        seq_vl_len = frame_vl["sequence"].str.len().values[0]

    result["light_immuno"] = len(range_vl) / seq_vl_len if seq_vl_len > 0 else 0.0
    result["heavy_immuno"] = len(range_vh) / seq_vh_len if seq_vh_len > 0 else 0.0

    total_len = seq_vh_len + seq_vl_len
    total_range = len(range_vh) + len(range_vl)
    result["total_immuno"] = total_range / total_len if total_len > 0 else 0.0

    return result


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------


@dataclass
class ScoredAntibody:
    """Full scored profile for a single antibody."""

    sample_id: str = ""
    data: dict = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a single-row DataFrame."""
        return pd.DataFrame([self.data])


def score_antibody(
    sample_id: str,
    sequences: dict[str, str],
    descriptors: StructuralDescriptors,
    cdr_annotation: PairCDRAnnotation,
    igblast_result: IgBlastResult,
    tango_result: Optional[TangoResult],
    netmhcii_result: Optional[NetMHCIIResult],
) -> ScoredAntibody:
    """Score a single antibody by integrating all analysis results.

    Parameters
    ----------
    sample_id : str
        The base sample name (e.g. ``"antibodyA"``).
    sequences : dict[str, str]
        Dict mapping sequence names to amino-acid strings.
    descriptors : StructuralDescriptors
        Structural descriptors (from open-source or MOE).
    cdr_annotation : PairCDRAnnotation
        CDR1/2/3 annotations for VL and VH.
    igblast_result : IgBlastResult
        IgBLAST humanness and germline info.
    tango_result : Optional[TangoResult]
        TANGO aggregation results (``None`` if skipped).
    netmhcii_result : Optional[NetMHCIIResult]
        NetMHCII immunogenicity results (``None`` if skipped).

    Returns
    -------
    ScoredAntibody
        All scores and annotations for the antibody.
    """
    vl_name = f"{sample_id}_VL"
    vh_name = f"{sample_id}_VH"
    light_seq = sequences.get(vl_name, "")
    heavy_seq = sequences.get(vh_name, "")

    # --- Base data from structural descriptors ---
    data = {"name": sample_id}
    data.update(descriptors.to_dict())

    # --- Sequences ---
    data["light_seq"] = light_seq
    data["heavy_seq"] = heavy_seq

    # --- Humanness ---
    data["humanness_light"] = igblast_result.humanness_light
    data["humanness_heavy"] = igblast_result.humanness_heavy
    data["average_humanness"] = igblast_result.average_humanness
    data["germline_light"] = igblast_result.germline_light
    data["germline_heavy"] = igblast_result.germline_heavy

    # --- CDR annotation & chemical liabilities ---
    light_cdr_info: dict[str, list[int]] = {"CDR1": [], "CDR2": [], "CDR3": []}
    heavy_cdr_info: dict[str, list[int]] = {"CDR1": [], "CDR2": [], "CDR3": []}

    if cdr_annotation.light:
        for cdr_name in ("CDR1", "CDR2", "CDR3"):
            cdr_seq = getattr(cdr_annotation.light, cdr_name, "")
            positions = _get_residue_positions(light_seq, cdr_seq) if cdr_seq else []
            light_cdr_info[cdr_name] = positions
            data[f"{cdr_name}_light"] = ";".join(str(x) for x in positions)
            data[f"cdr{cdr_name[-1]}_aa_light"] = cdr_seq

    if cdr_annotation.heavy:
        for cdr_name in ("CDR1", "CDR2", "CDR3"):
            cdr_seq = getattr(cdr_annotation.heavy, cdr_name, "")
            positions = _get_residue_positions(heavy_seq, cdr_seq) if cdr_seq else []
            heavy_cdr_info[cdr_name] = positions
            data[f"{cdr_name}_heavy"] = ";".join(str(x) for x in positions)
            data[f"cdr{cdr_name[-1]}_aa_heavy"] = cdr_seq

    light_penalty = _assign_penalty(light_seq, light_cdr_info, "light") if light_seq else 0
    heavy_penalty = _assign_penalty(heavy_seq, heavy_cdr_info, "heavy") if heavy_seq else 0
    data["light_liabilities"] = light_penalty
    data["heavy_liabilities"] = heavy_penalty
    data["chem_liabilities"] = light_penalty + heavy_penalty

    # --- Aggregation propensity (TANGO) ---
    if tango_result is not None:
        heavy_agg_norm = (tango_result.heavy_agg / len(heavy_seq)) if heavy_seq else np.nan
        light_agg_norm = (tango_result.light_agg / len(light_seq)) if light_seq else np.nan
        data["heavy_agg"] = heavy_agg_norm
        data["light_agg"] = light_agg_norm
        total_len = len(heavy_seq) + len(light_seq)
        if total_len > 0:
            data["total_agg"] = (heavy_agg_norm * len(heavy_seq) + light_agg_norm * len(light_seq)) / total_len
        else:
            data["total_agg"] = np.nan
    else:
        data["heavy_agg"] = np.nan
        data["light_agg"] = np.nan
        data["total_agg"] = np.nan

    # --- Immunogenicity (NetMHCII) ---
    if netmhcii_result is not None and not netmhcii_result.is_empty:
        immuno = _calculate_immunogenicity(netmhcii_result, sequences, sample_id)
        data.update(immuno)
    else:
        # Use NaN, not 0.0 — zero would be misinterpreted during Z-score
        # normalization as "perfect immunogenicity", inflating total_immuno_norm to 3.0.
        data["light_immuno"] = np.nan
        data["heavy_immuno"] = np.nan
        data["total_immuno"] = np.nan

    logger.info("Scored antibody %s", sample_id)
    return ScoredAntibody(sample_id=sample_id, data=data)
