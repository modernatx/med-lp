"""FASTA validation — validate amino-acid sequences and pair VH/VL chains.

This module is a Python-native reimplementation of the original ``check_fasta.py`` script
from the Nextflow pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

logger = logging.getLogger(__name__)

# 20 standard amino acids (no selenocysteine / pyrrolysine)
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------


@dataclass
class ValidationResult:
    """Outcome of FASTA validation for a single input file."""

    source_file: Path
    paired_records: list[SeqRecord] = field(default_factory=list)
    failed_records: list[tuple[SeqRecord, str]] = field(default_factory=list)

    @property
    def sample_ids(self) -> list[str]:
        """Return unique sample base-IDs derived from paired records."""
        ids: list[str] = []
        seen: set[str] = set()
        for rec in self.paired_records:
            base = _base_id(rec.id)
            if base not in seen:
                seen.add(base)
                ids.append(base)
        return ids


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _base_id(seq_id: str) -> str:
    """Strip the ``_VH`` / ``_VL`` suffix to get the sample base name."""
    for suffix in ("_VH", "_VL"):
        if seq_id.endswith(suffix):
            return seq_id[: -len(suffix)]
    return seq_id


def validate_sequence(sequence: str) -> tuple[bool, str]:
    """Check that *sequence* contains only valid amino acids.

    Leading/trailing ``X`` residues are stripped before checking.
    Returns ``(is_valid, cleaned_sequence)``.
    """
    cleaned = sequence.strip("X")
    if not cleaned:
        return False, cleaned
    if all(ch in VALID_AA for ch in cleaned):
        return True, cleaned
    return False, cleaned


def _parse_fasta(fasta_path: Path) -> tuple[list[SeqRecord], list[tuple[SeqRecord, str]]]:
    """Parse *fasta_path* and separate valid / invalid records."""
    valid: list[SeqRecord] = []
    invalid: list[tuple[SeqRecord, str]] = []
    for record in SeqIO.parse(str(fasta_path), "fasta"):
        if not record.seq:
            invalid.append((record, "Empty sequence"))
            continue
        ok, cleaned = validate_sequence(str(record.seq))
        if ok:
            record.seq = Seq(cleaned)
            valid.append(record)
        else:
            invalid.append((record, "Contains non-standard amino acids"))
    return valid, invalid


def _fix_ids(records: list[SeqRecord]) -> list[SeqRecord]:
    """Ensure no ID starts with ``>`` (BioPython edge case)."""
    for rec in records:
        if rec.id.startswith(">"):
            rec.id = rec.id[1:]
            rec.name = rec.name.lstrip(">") if rec.name.startswith(">") else rec.name
    return records


def _find_pairs(records: list[SeqRecord]) -> tuple[list[SeqRecord], list[tuple[SeqRecord, str]]]:
    """Pair VH/VL records.  Returns ``(paired, unpaired)``."""
    buckets: dict[str, list[SeqRecord]] = {}
    for rec in records:
        base = _base_id(rec.id)
        buckets.setdefault(base, []).append(rec)

    paired: list[SeqRecord] = []
    unpaired: list[tuple[SeqRecord, str]] = []
    for base, members in buckets.items():
        ids = {rec.id.split("_")[-1] for rec in members}
        if ids >= {"VH", "VL"} and len(members) == 2:
            # VL first, then VH (matches original pipeline convention)
            members.sort(key=lambda r: r.id.endswith("_VH"))
            paired.extend(members)
        else:
            for rec in members:
                unpaired.append((rec, "Unpaired sequence after AA validation"))
    return paired, unpaired


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_fasta(fasta_path: Path) -> ValidationResult:
    """Validate a single FASTA file.

    1. Check amino-acid composition (strip leading/trailing ``X``).
    2. Pair VH / VL sequences.

    Returns a :class:`ValidationResult`.
    """
    valid, invalid = _parse_fasta(fasta_path)
    valid = _fix_ids(valid)
    paired, unpaired = _find_pairs(valid)
    failed = invalid + unpaired

    result = ValidationResult(source_file=fasta_path, paired_records=paired, failed_records=failed)

    if failed:
        logger.warning("%s: %d sequence(s) failed validation", fasta_path.name, len(failed))
    logger.info("%s: %d paired sequence(s) validated", fasta_path.name, len(paired))
    return result


def validate_directory(input_dir: Path) -> list[ValidationResult]:
    """Validate all ``.fasta`` files in *input_dir*."""
    results: list[ValidationResult] = []
    fastas = sorted(input_dir.glob("*.fasta"))
    if not fastas:
        logger.warning("No .fasta files found in %s", input_dir)
    for fp in fastas:
        results.append(validate_fasta(fp))
    return results


def write_validated(result: ValidationResult, output_dir: Path) -> Path:
    """Write validated pairs to *output_dir* and return the output path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"validated.{result.source_file.name}"
    SeqIO.write(result.paired_records, str(out_path), "fasta")

    if result.failed_records:
        fail_path = output_dir / f"failed_samples.{result.source_file.name}"
        with open(fail_path, "w") as fh:
            for rec, reason in result.failed_records:
                fh.write(f">{rec.id}\n{rec.seq}\nReason: {reason}\n\n")

    return out_path


def split_pairs(records: Sequence[SeqRecord]) -> list[tuple[str, list[SeqRecord]]]:
    """Split a flat list of paired records into ``(sample_id, [VL, VH])`` tuples."""
    pairs: list[tuple[str, list[SeqRecord]]] = []
    for i in range(0, len(records), 2):
        vl, vh = records[i], records[i + 1]
        sample_id = _base_id(vl.id)
        pairs.append((sample_id, [vl, vh]))
    return pairs
