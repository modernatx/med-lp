"""Integration tests — run the full pipeline on a single antibody.

These tests exercise the end-to-end pipeline using the bundled
Trastuzumab test data in ``data/``.

* ``test_run_from_fasta``  requires ImmuneBuilder (default or ``medlp-cuda`` env)
* ``test_run_from_pdb``    works without ImmuneBuilder

Both skip TANGO, NetMHCII, and MOE so only open-source tools are needed.
Run with:

    pixi run test                   # all tests (unit + integration)
    pixi run test-integration        # integration tests only
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pandas as pd
import pytest

from medlp.config import MedLPConfig
from medlp.pipeline import run_pipeline

# ---------------------------------------------------------------------------
# Paths to bundled test data
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_TEST_OUTPUT_DIR = _REPO_ROOT / "tests-output"
_FASTA_FILE = _DATA_DIR / "Trastuzumab_iv.fasta"
_PDB_FILE = _DATA_DIR / "Trastuzumab_iv.pdb"

# ---------------------------------------------------------------------------
# Markers / skip conditions
# ---------------------------------------------------------------------------

_has_immunebuilder = importlib.util.find_spec("ImmuneBuilder") is not None
_has_igblastp = shutil.which("igblastp") is not None

requires_immunebuilder = pytest.mark.skipif(
    not _has_immunebuilder,
    reason="ImmuneBuilder not installed (use 'structure' or 'full' env)",
)
requires_igblastp = pytest.mark.skipif(
    not _has_igblastp,
    reason="igblastp not found on PATH (install via pixi / bioconda)",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _prepare_test_run_dir(test_name: str) -> Path:
    """Create a clean repo-local output directory for an integration test."""
    run_dir = _TEST_OUTPUT_DIR / test_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _make_fasta_input_dir(run_dir: Path) -> Path:
    """Copy the bundled FASTA into a repo-local test input directory."""
    input_dir = run_dir / "input_fasta"
    input_dir.mkdir()
    shutil.copy(_FASTA_FILE, input_dir / _FASTA_FILE.name)
    return input_dir


def _make_pdb_input_dir(run_dir: Path) -> Path:
    """Copy the bundled PDB into a repo-local test input directory."""
    input_dir = run_dir / "input_pdb"
    input_dir.mkdir()
    shutil.copy(_PDB_FILE, input_dir / _PDB_FILE.name)
    return input_dir


def _base_config(**overrides) -> dict:
    """Shared config kwargs — skip all licensed tools."""
    defaults = dict(
        skip_tango=True,
        skip_netmhcii=True,
        skip_moe=True,
        skip_moe_descriptors=True,
        generate_reference=True,  # self-normalize so no marketed CSV needed
        force_rerun=True,
    )
    defaults.update(overrides)
    return defaults


# ---------------------------------------------------------------------------
# Expected scored-CSV columns (subset)
# ---------------------------------------------------------------------------

_REQUIRED_COLUMNS = {
    "name",
    "BSA_LC_HC",
    "pro_pI_3D",
    "dip_hyd_ratio",
    "patch_ratio",
    "HI",
    "average_humanness",
    "chem_liabilities",
}

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@requires_igblastp
@requires_immunebuilder
def test_run_from_fasta() -> None:
    """Full pipeline run: FASTA → structure → descriptors → score → normalize."""
    run_dir = _prepare_test_run_dir("test_run_from_fasta")
    input_dir = _make_fasta_input_dir(run_dir)
    output_dir = run_dir / "output_fasta"

    config = MedLPConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        **_base_config(),
    )

    result_path = run_pipeline(config)

    # -- Output file exists --------------------------------------------------
    assert result_path.exists(), f"Result CSV not found: {result_path}"

    # -- Readable as CSV with expected columns --------------------------------
    df = pd.read_csv(result_path)
    assert len(df) >= 1, "Expected at least one scored antibody row"

    missing = _REQUIRED_COLUMNS - set(df.columns)
    assert not missing, f"Missing columns in output: {missing}"

    # -- Sample ID matches input filename -------------------------------------
    assert "Trastuzumab_iv" in df["name"].iloc[0]

    # -- Structural descriptors are numeric (not all NaN) ---------------------
    for col in ("BSA_LC_HC", "pro_pI_3D", "HI"):
        assert df[col].notna().any(), f"Column {col} is entirely NaN"

    # -- Structure directory was created with a PDB ---------------------------
    sample_dir = output_dir / "samples" / "Trastuzumab_iv"
    struct_dir = sample_dir / "structure"
    assert struct_dir.exists(), f"Structure directory not found: {struct_dir}"
    pdb_files = list(struct_dir.glob("*.pdb"))
    assert len(pdb_files) >= 1, "No PDB file generated by ImmuneBuilder"


@requires_igblastp
def test_run_from_pdb() -> None:
    """Full pipeline run: PDB → extract sequences → descriptors → score → normalize."""
    run_dir = _prepare_test_run_dir("test_run_from_pdb")
    input_dir = _make_pdb_input_dir(run_dir)
    output_dir = run_dir / "output_pdb"

    config = MedLPConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        pdb_input=True,
        **_base_config(),
    )

    result_path = run_pipeline(config)

    # -- Output file exists --------------------------------------------------
    assert result_path.exists(), f"Result CSV not found: {result_path}"

    # -- Readable as CSV with expected columns --------------------------------
    df = pd.read_csv(result_path)
    assert len(df) >= 1, "Expected at least one scored antibody row"

    missing = _REQUIRED_COLUMNS - set(df.columns)
    assert not missing, f"Missing columns in output: {missing}"

    # -- Sample ID derived from PDB filename ----------------------------------
    assert "Trastuzumab_iv" in df["name"].iloc[0]

    # -- Structural descriptors are numeric (not all NaN) ---------------------
    for col in ("BSA_LC_HC", "pro_pI_3D", "HI"):
        assert df[col].notna().any(), f"Column {col} is entirely NaN"

    # -- Scored CSV also produced ---------------------------------------------
    scored_csv = output_dir / "results" / "newScoredAntibodies.csv"
    assert scored_csv.exists(), f"Scored CSV not found: {scored_csv}"
