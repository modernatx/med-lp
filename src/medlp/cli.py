"""medlp — Medicine-Likeness Profiler CLI.

A Typer-based command-line interface for the antibody developability scoring
pipeline.

Usage:
    medlp run -i <input_dir> -o <output_dir> [options]
    medlp run-from-pdb -i <pdb_dir> -o <output_dir> [options]
    medlp validate -i <input_dir>
    medlp normalize --scored <csv> --marketed <csv>
    medlp setup-db
    medlp check
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from medlp import __version__
from medlp.config import MedLPConfig, default_hla_alleles_path
from medlp.prefs import PREFS_PATH, clear_prefs, load_prefs, save_prefs

app = typer.Typer(
    name="medlp",
    help="Medicine-Likeness Profiler — antibody developability scoring pipeline.",
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet noisy libraries
    logging.getLogger("Bio").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"medlp {__version__}")
        raise typer.Exit()


def _save_tool_prefs(
    moe_path: Optional[str],
    tango_path: Optional[str],
    tango_options: Optional[str],
    netmhcii_path: Optional[str],
) -> None:
    """Persist any explicitly supplied tool paths for future runs."""
    updates = {
        "moe_path": moe_path,
        "tango_path": tango_path,
        "tango_options": tango_options,
        "netmhcii_path": netmhcii_path,
    }
    if any(v is not None for v in updates.values()):
        save_prefs(updates)
        saved = [k for k, v in updates.items() if v is not None]
        console.print(f"  [dim]Saved tool path(s) to {PREFS_PATH}: {', '.join(saved)}[/]")


# -----------------------------------------------------------------------
# Main command: run
# -----------------------------------------------------------------------


@app.command()
def run(
    # -- I/O -------------------------------------------------------------------
    input_dir: Path = typer.Option(
        ...,
        "--input-dir",
        "-i",
        help="Directory containing input FASTA files.",
        exists=True,
        file_okay=False,
        resolve_path=True,
    ),
    output_dir: Path = typer.Option(
        Path("medlp_output"),
        "--output-dir",
        "-o",
        help="Output directory for results.",
        resolve_path=True,
    ),
    marketed_scores: Optional[Path] = typer.Option(
        None,
        "--marketed-scores",
        "-m",
        help="CSV of marketed antibody scores for normalization.",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    # -- MOE options -----------------------------------------------------------
    moe_path: Optional[str] = typer.Option(None, "--moe-path", help="Path to MOE 'moebatch' binary."),
    use_moe_structure: bool = typer.Option(
        False,
        "--use-moe-structure",
        help="Use MOE for structure generation instead of ImmuneBuilder.",
    ),
    skip_moe: bool = typer.Option(False, "--skip-moe", help="Do not use MOE even if available."),
    skip_moe_descriptors: bool = typer.Option(
        False,
        "--skip-moe-descriptors",
        help="Skip all MOE SVL scripts: use open-source tools for descriptors (FreeSASA/BioPython/propka) and "
        "CDR annotation (ANARCI).",
    ),
    # -- IgBLAST options -------------------------------------------------------
    igblast_db: Optional[Path] = typer.Option(
        None,
        "--igblast-db",
        help="Path prefix for IgBLAST germline DB (auto-downloaded if not set).",
    ),
    num_alignments: int = typer.Option(5, "--num-alignments", help="IgBLAST: number of V-gene alignments."),
    evalue: float = typer.Option(1.0, "--evalue", help="IgBLAST: E-value threshold."),
    species: str = typer.Option("human", "--species", help="IgBLAST: species for germline DB."),
    # -- CDR annotation --------------------------------------------------------
    numbering_scheme: str = typer.Option(
        "chothia",
        "--numbering-scheme",
        help="ANARCI antibody numbering scheme for CDR extraction. Options: chothia, imgt, kabat, martin.",
    ),
    # -- TANGO options ---------------------------------------------------------
    tango_path: Optional[str] = typer.Option(None, "--tango-path", help="Path to TANGO 'agadirwrapper' binary."),
    tango_options: Optional[str] = typer.Option(
        None,
        "--tango-options",
        help="Path to TANGO Options.txt file (auto-detected next to binary or from bundled default).",
    ),
    skip_tango: bool = typer.Option(False, "--skip-tango", help="Skip TANGO aggregation analysis."),
    # -- NetMHCII & HLA options ------------------------------------------------
    netmhcii_path: Optional[str] = typer.Option(None, "--netmhcii-path", help="Path to 'mhc_II_binding.py'."),
    netmhcii_method: str = typer.Option("netmhciipan_el", "--netmhcii-method", help="NetMHCII prediction method."),
    netmhcii_lengths: int = typer.Option(15, "--netmhcii-lengths", help="Peptide length for NetMHCII."),
    rank_filter: float = typer.Option(1.0, "--rank-filter", help="NetMHCII percentile rank cutoff."),
    hla_alleles: Optional[Path] = typer.Option(
        default_hla_alleles_path(),
        "--hla-alleles",
        help="Path to text file with HLA class II alleles (one per line).",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    skip_netmhcii: bool = typer.Option(False, "--skip-netmhcii", help="Skip NetMHCII immunogenicity analysis."),
    # -- Normalization ---------------------------------------------------------
    generate_reference: bool = typer.Option(
        False,
        "--generate-reference",
        help="Normalize the input against itself (self-normalization).",
    ),
    # -- Parallelism & resource control ----------------------------------------
    max_workers: int = typer.Option(
        0,
        "--max-workers",
        "-j",
        help="Max parallel processes (0 = auto-detect half of available CPUs).",
    ),
    moe_workers: int = typer.Option(
        8,
        "--moe-workers",
        help="Max concurrent MOE licence slots.",
    ),
    gpu_workers: int = typer.Option(
        2,
        "--gpu-workers",
        help="Max concurrent ImmuneBuilder GPU workers.",
    ),
    use_gpu: Optional[bool] = typer.Option(
        None,
        "--use-gpu/--no-gpu",
        help="Force GPU on/off for ImmuneBuilder (default: auto-detect).",
    ),
    # -- Execution control -----------------------------------------------------
    force_rerun: bool = typer.Option(
        False,
        "--force-rerun",
        help="Ignore existing outputs and rerun all steps from scratch.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Print version and exit.",
    ),
) -> None:
    """Run the full medicine-likeness scoring pipeline."""
    _setup_logging(verbose)

    # Persist any explicitly provided tool paths for future runs
    _save_tool_prefs(moe_path, tango_path, tango_options, netmhcii_path)

    config = MedLPConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        marketed_scores=marketed_scores,
        hla_alleles=hla_alleles,
        generate_reference=generate_reference,
        igblast_db=igblast_db,
        num_alignments=num_alignments,
        evalue=evalue,
        species=species,
        netmhcii_method=netmhcii_method,
        netmhcii_lengths=netmhcii_lengths,
        rank_filter=rank_filter,
        moe_path=moe_path,
        tango_path=tango_path,
        tango_options=tango_options,
        netmhcii_path=netmhcii_path,
        skip_tango=skip_tango,
        skip_netmhcii=skip_netmhcii,
        skip_moe=skip_moe,
        skip_moe_descriptors=skip_moe_descriptors,
        use_moe_structure=use_moe_structure,
        numbering_scheme=numbering_scheme,
        max_workers=max_workers,
        moe_workers=moe_workers,
        gpu_workers=gpu_workers,
        use_gpu=use_gpu,
        force_rerun=force_rerun,
    )

    from medlp.pipeline import run_pipeline

    try:
        result_path = run_pipeline(config)
        console.print(f"\n[bold green]Done![/] Results at: {result_path}")
    except SystemExit:
        raise
    except Exception as exc:
        console.print(f"\n[bold red]Error:[/] {exc}")
        if verbose:
            import traceback

            traceback.print_exc()
        raise typer.Exit(1)


# -----------------------------------------------------------------------
# run-from-pdb
# -----------------------------------------------------------------------


@app.command(name="run-from-pdb")
def run_from_pdb(
    # -- I/O -------------------------------------------------------------------
    input_dir: Path = typer.Option(
        ...,
        "--input-dir",
        "-i",
        help="Directory containing input PDB files (one per antibody).",
        exists=True,
        file_okay=False,
        resolve_path=True,
    ),
    output_dir: Path = typer.Option(
        Path("medlp_output"),
        "--output-dir",
        "-o",
        help="Output directory for results.",
        resolve_path=True,
    ),
    marketed_scores: Optional[Path] = typer.Option(
        None,
        "--marketed-scores",
        "-m",
        help="CSV of marketed antibody scores for normalization.",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    # -- MOE options -----------------------------------------------------------
    moe_path: Optional[str] = typer.Option(None, "--moe-path", help="Path to MOE 'moebatch' binary."),
    skip_moe: bool = typer.Option(False, "--skip-moe", help="Do not use MOE even if available."),
    skip_moe_descriptors: bool = typer.Option(
        False,
        "--skip-moe-descriptors",
        help="Skip all MOE SVL scripts: use open-source tools for descriptors (FreeSASA/BioPython/propka) and "
        "CDR annotation (ANARCI).",
    ),
    # -- IgBLAST options -------------------------------------------------------
    igblast_db: Optional[Path] = typer.Option(
        None,
        "--igblast-db",
        help="Path prefix for IgBLAST germline DB (auto-downloaded if not set).",
    ),
    num_alignments: int = typer.Option(5, "--num-alignments", help="IgBLAST: number of V-gene alignments."),
    evalue: float = typer.Option(1.0, "--evalue", help="IgBLAST: E-value threshold."),
    species: str = typer.Option("human", "--species", help="IgBLAST: species for germline DB."),
    # -- CDR annotation --------------------------------------------------------
    numbering_scheme: str = typer.Option(
        "chothia",
        "--numbering-scheme",
        help="ANARCI antibody numbering scheme for CDR extraction. Options: chothia, imgt, kabat, martin.",
    ),
    # -- TANGO options ---------------------------------------------------------
    tango_path: Optional[str] = typer.Option(None, "--tango-path", help="Path to TANGO 'agadirwrapper' binary."),
    tango_options: Optional[str] = typer.Option(
        None,
        "--tango-options",
        help="Path to TANGO Options.txt file (auto-detected next to binary or from bundled default).",
    ),
    skip_tango: bool = typer.Option(False, "--skip-tango", help="Skip TANGO aggregation analysis."),
    # -- NetMHCII & HLA options ------------------------------------------------
    netmhcii_path: Optional[str] = typer.Option(None, "--netmhcii-path", help="Path to 'mhc_II_binding.py'."),
    netmhcii_method: str = typer.Option("netmhciipan_el", "--netmhcii-method", help="NetMHCII prediction method."),
    netmhcii_lengths: int = typer.Option(15, "--netmhcii-lengths", help="Peptide length for NetMHCII."),
    rank_filter: float = typer.Option(1.0, "--rank-filter", help="NetMHCII percentile rank cutoff."),
    hla_alleles: Optional[Path] = typer.Option(
        default_hla_alleles_path(),
        "--hla-alleles",
        help="Path to text file with HLA class II alleles (one per line).",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    skip_netmhcii: bool = typer.Option(False, "--skip-netmhcii", help="Skip NetMHCII immunogenicity analysis."),
    # -- Normalization ---------------------------------------------------------
    generate_reference: bool = typer.Option(
        False,
        "--generate-reference",
        help="Normalize the input against itself (self-normalization).",
    ),
    # -- Parallelism & resource control ----------------------------------------
    max_workers: int = typer.Option(
        0,
        "--max-workers",
        "-j",
        help="Max parallel processes (0 = auto-detect half of available CPUs).",
    ),
    moe_workers: int = typer.Option(
        8,
        "--moe-workers",
        help="Max concurrent MOE licence slots.",
    ),
    gpu_workers: int = typer.Option(
        2,
        "--gpu-workers",
        help="Max concurrent ImmuneBuilder GPU workers.",
    ),
    use_gpu: Optional[bool] = typer.Option(
        None,
        "--use-gpu/--no-gpu",
        help="Force GPU on/off for ImmuneBuilder (default: auto-detect).",
    ),
    # -- Execution control -----------------------------------------------------
    force_rerun: bool = typer.Option(
        False,
        "--force-rerun",
        help="Ignore existing outputs and rerun all steps from scratch.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Print version and exit.",
    ),
) -> None:
    """Run the pipeline from pre-computed PDB structures.

    Input directory should contain .pdb files with chains L (light) and
    H (heavy).  Sample IDs are derived from filenames (e.g. 1FL5.pdb -> 1FL5).
    Sequences are extracted directly from the PDB — no FASTA input required.
    Structure prediction is skipped entirely.
    """
    _setup_logging(verbose)

    config = MedLPConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        marketed_scores=marketed_scores,
        hla_alleles=hla_alleles,
        generate_reference=generate_reference,
        igblast_db=igblast_db,
        num_alignments=num_alignments,
        evalue=evalue,
        species=species,
        netmhcii_method=netmhcii_method,
        netmhcii_lengths=netmhcii_lengths,
        rank_filter=rank_filter,
        moe_path=moe_path,
        tango_path=tango_path,
        tango_options=tango_options,
        netmhcii_path=netmhcii_path,
        skip_tango=skip_tango,
        skip_netmhcii=skip_netmhcii,
        skip_moe=skip_moe,
        skip_moe_descriptors=skip_moe_descriptors,
        use_moe_structure=False,
        numbering_scheme=numbering_scheme,
        max_workers=max_workers,
        moe_workers=moe_workers,
        gpu_workers=gpu_workers,
        use_gpu=use_gpu,
        force_rerun=force_rerun,
        pdb_input=True,
    )

    # Persist any explicitly provided tool paths for future runs
    _save_tool_prefs(moe_path, tango_path, tango_options, netmhcii_path)

    from medlp.pipeline import run_pipeline

    try:
        result_path = run_pipeline(config)
        console.print(f"\n[bold green]Done![/] Results at: {result_path}")
    except SystemExit:
        raise
    except Exception as exc:
        console.print(f"\n[bold red]Error:[/] {exc}")
        if verbose:
            import traceback

            traceback.print_exc()
        raise typer.Exit(1)


# -----------------------------------------------------------------------
# validate
# -----------------------------------------------------------------------


@app.command()
def validate(
    input_dir: Path = typer.Option(
        ...,
        "--input-dir",
        "-i",
        help="Directory containing input FASTA files.",
        exists=True,
        file_okay=False,
        resolve_path=True,
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Directory for validated output (default: input_dir/validated/).",
        resolve_path=True,
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Validate FASTA files only (no analysis)."""
    _setup_logging(verbose)
    from medlp.validate import validate_directory, write_validated

    if output_dir is None:
        output_dir = input_dir / "validated"

    results = validate_directory(input_dir)
    total_pairs = 0
    total_failed = 0
    for vr in results:
        write_validated(vr, output_dir)
        total_pairs += len(vr.paired_records) // 2
        total_failed += len(vr.failed_records)

    console.print(f"✓ {total_pairs} pair(s) validated, {total_failed} sequence(s) failed")
    console.print(f"  Output: {output_dir}")


# -----------------------------------------------------------------------
# normalize
# -----------------------------------------------------------------------


@app.command()
def normalize(
    scored: Path = typer.Option(
        ...,
        "--scored",
        "-s",
        help="CSV of scored antibodies.",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    marketed: Optional[Path] = typer.Option(
        None,
        "--marketed",
        "-m",
        help="CSV of marketed antibody reference (omit for self-normalization).",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Output directory (default: same as scored CSV).",
        resolve_path=True,
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Normalize scored antibodies against a marketed-antibody reference."""
    _setup_logging(verbose)
    from medlp.normalize import normalize_antibodies

    out = normalize_antibodies(scored, marketed, output_dir)
    console.print(f"✓ Normalized antibodies: {out}")


# -----------------------------------------------------------------------
# setup-db
# -----------------------------------------------------------------------


@app.command(name="setup-db")
def setup_db(
    species: str = typer.Option("human", "--species", help="Species for germline DB."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Download IgBLAST IMGT germline database."""
    _setup_logging(verbose)
    from medlp.config import DEFAULT_DATA_DIR
    from medlp.igblast import _find_igdata, ensure_igblast_db

    # Show IGDATA detection
    igdata = _find_igdata()
    if igdata:
        console.print(f"  IGDATA detected: {igdata}")
    else:
        console.print("[yellow]  IGDATA not detected — set IGDATA env var or install IgBLAST via pixi.[/]")

    db = ensure_igblast_db(DEFAULT_DATA_DIR, species)
    console.print(f"✓ IgBLAST DB ready: {db}")


# -----------------------------------------------------------------------
# check
# -----------------------------------------------------------------------


@app.command()
def check(
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Verify that all required tools are available on PATH."""
    _setup_logging(verbose)

    tools = {
        "igblastp": ("IgBLAST", "Required", "pixi install (via bioconda)"),
        "hmmscan": ("HMMER (for ANARCI)", "Required", "pixi install (via bioconda)"),
        "moebatch": ("MOE", "Optional", "Set MOE_PATH or --moe-path"),
        "agadirwrapper": ("TANGO", "Optional", "Set TANGO_PATH or --tango-path"),
        "mhc_II_binding.py": ("NetMHCII (IEDB)", "Optional", "Download from tools.iedb.org"),
    }

    table = Table(title="medlp — Tool Availability")
    table.add_column("Tool", style="bold")
    table.add_column("Binary", style="dim")
    table.add_column("Status")
    table.add_column("Required?")
    table.add_column("Install hint", style="dim")

    all_required_ok = True
    for binary, (name, req, hint) in tools.items():
        found = shutil.which(binary)
        if found:
            status = f"[green]✓ Found[/] ({found})"
        else:
            # Also check environment variables
            import os

            env_map = {
                "moebatch": "MOE_PATH",
                "agadirwrapper": "TANGO_PATH",
                "mhc_II_binding.py": "NETMHCII_PATH",
            }
            env_val = os.environ.get(env_map.get(binary, ""))
            if env_val:
                status = f"[green]✓ Env[/] ({env_val})"
            else:
                status = "[red]✗ Not found[/]"
                if req == "Required":
                    all_required_ok = False

        table.add_row(name, binary, status, req, hint)

    # IgBLAST IGDATA check
    from medlp.igblast import _find_igdata

    igdata = _find_igdata()
    if igdata:
        table.add_row("IgBLAST IGDATA", str(igdata), "[green]✓ Found[/]", "Required", "Auto-detected from igblastp")
    else:
        table.add_row(
            "IgBLAST IGDATA",
            "IGDATA env / share/igblast/",
            "[red]✗ Not found[/]",
            "Required",
            "Set IGDATA or install via pixi",
        )
        all_required_ok = False

    # Python packages
    py_packages = {
        "biopython": "Bio",
        "pandas": "pandas",
        "numpy": "numpy",
        "freesasa": "freesasa",
        "anarci": "anarci",
        "ImmuneBuilder": "ImmuneBuilder",
        "typer": "typer",
    }
    table.add_section()
    import importlib.util

    for pkg_name, import_name in py_packages.items():
        # Use find_spec to check availability without triggering full import
        # (avoids cascading dependency failures like ImmuneBuilder -> pdbfixer)
        spec = importlib.util.find_spec(import_name)
        if spec is not None:
            if pkg_name == "ImmuneBuilder":
                # Also verify that model weights are present (they are downloaded
                # separately from Zenodo and not included in the pip package).
                import os as _os

                try:
                    weights_dir = _os.path.join(_os.path.dirname(spec.origin), "trained_model")
                    missing = [
                        f"antibody_model_{i}"
                        for i in range(1, 5)
                        if not _os.path.exists(_os.path.join(weights_dir, f"antibody_model_{i}"))
                        or _os.path.getsize(_os.path.join(weights_dir, f"antibody_model_{i}")) == 0
                    ]
                    if missing:
                        status = "[yellow]✓ Installed (weights missing — run: pixi run download-weights)[/]"
                    else:
                        status = "[green]✓ Installed (weights present)[/]"
                except Exception:
                    status = "[green]✓ Installed[/]"
            else:
                status = "[green]✓ Installed[/]"
        else:
            status = "[red]✗ Not installed[/]"

        req = "Optional" if pkg_name == "ImmuneBuilder" else "Required"
        if spec is None and req == "Required":
            all_required_ok = False
        table.add_row(pkg_name, import_name, status, req, "pip install / pixi install")

    console.print(table)

    if not all_required_ok:
        console.print("\n[bold red]Some required tools are missing![/]")
        raise typer.Exit(1)
    else:
        console.print("\n[bold green]All required tools available.[/]")


# -----------------------------------------------------------------------
# visualize
# -----------------------------------------------------------------------


@app.command()
def visualize(
    scored: Path = typer.Option(
        ...,
        "--scored",
        "-s",
        help="CSV of scored/normalized antibodies.",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    marketed: Path = typer.Option(
        ...,
        "--marketed",
        "-m",
        help="CSV of marketed antibody reference.",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Output directory for plots.",
        resolve_path=True,
    ),
    top_n: int = typer.Option(5, "--top-n", help="Number of top candidates to plot."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate visualization plots for top-scoring antibodies."""
    _setup_logging(verbose)
    from medlp.visualize import visualize_results

    if output_dir is None:
        output_dir = scored.parent / "plots"

    plots = visualize_results(scored, marketed, output_dir, top_n)
    console.print(f"✓ Generated {len(plots)} plot(s) in {output_dir}")


# -----------------------------------------------------------------------
# config  (show / clear saved preferences)
# -----------------------------------------------------------------------


@app.command(name="config")
def show_config(
    clear: bool = typer.Option(False, "--clear", help="Delete all saved preferences."),
) -> None:
    """Show or clear the saved tool-path preferences.

    Paths saved via ``--tango-path``, ``--moe-path``, ``--netmhcii-path``,
    and ``--tango-options`` are stored in:

        ~/.config/medlp/prefs.json

    and used automatically on subsequent runs.
    """
    if clear:
        clear_prefs()
        console.print(f"[green]✓[/] Cleared saved preferences ({PREFS_PATH})")
        return

    prefs = load_prefs()
    if not prefs:
        console.print(
            f"[dim]No saved preferences found.[/]\n"
            f"  File: {PREFS_PATH}\n\n"
            "  Use [bold]--tango-path[/], [bold]--moe-path[/], etc. during a run\n"
            "  to save them automatically for future use."
        )
        return

    table = Table(title=f"Saved preferences  ({PREFS_PATH})")
    table.add_column("Key", style="bold")
    table.add_column("Value")
    for key, val in sorted(prefs.items()):
        from pathlib import Path as _Path

        exists = _Path(val).exists() if val else False
        status = "[green]✓[/]" if exists else "[yellow]? (path not found)[/]"
        table.add_row(key, f"{val}  {status}")
    console.print(table)
    console.print("\n  Run [bold]medlp config --clear[/] to reset.")


if __name__ == "__main__":
    app()
