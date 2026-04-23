"""Tests for the FASTA validation module."""

from pathlib import Path

from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from medlp.validate import (
    split_pairs,
    validate_fasta,
    validate_sequence,
)


class TestValidateSequence:
    def test_valid_sequence(self):
        ok, cleaned = validate_sequence("ACDEFGHIKLMNPQRSTVWY")
        assert ok is True
        assert cleaned == "ACDEFGHIKLMNPQRSTVWY"

    def test_strip_leading_trailing_x(self):
        ok, cleaned = validate_sequence("XACDEFX")
        assert ok is True
        assert cleaned == "ACDEF"

    def test_invalid_character(self):
        ok, _ = validate_sequence("ACDE1GHI")
        assert ok is False

    def test_empty_after_strip(self):
        ok, _ = validate_sequence("XXX")
        assert ok is False

    def test_selenocysteine_rejected(self):
        ok, _ = validate_sequence("ACUDEF")
        assert ok is False


class TestValidateFasta:
    def _write_fasta(self, records: list[SeqRecord], tmpdir: Path) -> Path:
        from Bio import SeqIO

        path = tmpdir / "test.fasta"
        SeqIO.write(records, str(path), "fasta")
        return path

    def test_valid_paired(self, tmp_path):
        records = [
            SeqRecord(Seq("DIQMTQSPS"), id="ab1_VL", description=""),
            SeqRecord(Seq("EVQLVESGG"), id="ab1_VH", description=""),
        ]
        fasta = self._write_fasta(records, tmp_path)
        result = validate_fasta(fasta)
        assert len(result.paired_records) == 2
        assert len(result.failed_records) == 0
        assert result.sample_ids == ["ab1"]

    def test_unpaired_rejected(self, tmp_path):
        records = [
            SeqRecord(Seq("DIQMTQSPS"), id="ab1_VL", description=""),
            SeqRecord(Seq("EVQLVESGG"), id="ab2_VH", description=""),
        ]
        fasta = self._write_fasta(records, tmp_path)
        result = validate_fasta(fasta)
        assert len(result.paired_records) == 0
        assert len(result.failed_records) == 2

    def test_invalid_aa_rejected(self, tmp_path):
        records = [
            SeqRecord(Seq("DIQM1QSPS"), id="ab1_VL", description=""),
            SeqRecord(Seq("EVQLVESGG"), id="ab1_VH", description=""),
        ]
        fasta = self._write_fasta(records, tmp_path)
        result = validate_fasta(fasta)
        # VL is invalid → pair cannot form → VH also rejected as unpaired
        assert len(result.paired_records) == 0

    def test_vl_comes_first(self, tmp_path):
        # VH listed before VL in file — output should reorder VL first
        records = [
            SeqRecord(Seq("EVQLVESGG"), id="ab1_VH", description=""),
            SeqRecord(Seq("DIQMTQSPS"), id="ab1_VL", description=""),
        ]
        fasta = self._write_fasta(records, tmp_path)
        result = validate_fasta(fasta)
        assert result.paired_records[0].id == "ab1_VL"
        assert result.paired_records[1].id == "ab1_VH"


class TestSplitPairs:
    def test_split(self):
        records = [
            SeqRecord(Seq("AAA"), id="ab1_VL"),
            SeqRecord(Seq("BBB"), id="ab1_VH"),
            SeqRecord(Seq("CCC"), id="ab2_VL"),
            SeqRecord(Seq("DDD"), id="ab2_VH"),
        ]
        pairs = split_pairs(records)
        assert len(pairs) == 2
        assert pairs[0][0] == "ab1"
        assert pairs[1][0] == "ab2"
