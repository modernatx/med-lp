"""End-to-end pipeline orchestrator (parallel, checkpoint-aware).

Coordinates all analysis steps using step-level parallelism:
  1. Validate FASTA / PDB input
  2. IgBLAST humanness        -- parallel across samples
  3. 3D structure generation   -- parallel (GPU-semaphore for ImmuneBuilder)
  4. Structural descriptors    -- parallel (MOE-semaphore if applicable)
  5. CDR annotation            -- parallel (MOE-semaphore if applicable)
  6. TANGO aggregation         -- parallel (if available)
  7. NetMHCII immunogenicity   -- parallel (if available)
  8. Score antibody            -- parallel (pure Python)
  9. Concatenate all scores
 10. Normalize against marketed reference

Resume behaviour:
  If the output directory already contains results from a prior run,
  each step checks for per-sample checkpoint files and skips completed
  work.  Use ``--force-rerun`` to override.
"""

from __future__ import annotations

import logging
import multiprocessing
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from Bio import SeqIO
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from medlp.cdr import PairCDRAnnotation
from medlp.config import MedLPConfig
from medlp.descriptors import StructuralDescriptors
from medlp.igblast import (
    IgBlastResult,
    ensure_igblast_db,
    identify_chain_types,
    select_vh_vl,
)
from medlp.netmhcii import NetMHCIIResult
from medlp.parallel import SampleResult, detect_hardware, run_step_parallel
from medlp.structure import validate_pdb_directory
from medlp.tango import TangoResult
from medlp.validate import (
    split_pairs,
    validate_directory,
    write_validated,
)
from medlp.workers import (
    _init_semaphores,
    worker_cdr,
    worker_descriptors,
    worker_igblast,
    worker_netmhcii,
    worker_score,
    worker_structure,
    worker_tango,
)

logger = logging.getLogger(__name__)
console = Console()


def _write_pair_fasta(
    sample_id: str,
    records: list,
    output_dir: Path,
) -> Path:
    """Write a VL+VH pair to a temporary FASTA file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = output_dir / f"{sample_id}.fasta"
    SeqIO.write(records, str(fasta_path), "fasta")
    return fasta_path


def _write_sequences_fasta(
    sample_id: str,
    sequences: dict[str, str],
    output_dir: Path,
) -> Path:
    """Write a sequences dict to a FASTA file (for PDB-input mode)."""
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

    output_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = output_dir / f"{sample_id}.fasta"
    records = [SeqRecord(Seq(seq), id=name, description="") for name, seq in sequences.items()]
    SeqIO.write(records, str(fasta_path), "fasta")
    return fasta_path


def _extract_sequences(records: list) -> dict[str, str]:
    """Convert BioPython records to a {name: sequence} dict."""
    return {rec.id: str(rec.seq) for rec in records}


def _fmt(val: object, precision: int = 4) -> str:
    """Format a value for display."""
    if isinstance(val, float):
        if np.isnan(val):
            return "[dim]--[/]"
        return f"{val:.{precision}f}"
    return str(val) if val else "[dim]--[/]"


def _collect_results(
    step_results: list[SampleResult],
    step_name: str,
) -> dict[str, Any]:
    """Collect parallel results into a dict keyed by sample_id."""
    out: dict[str, Any] = {}
    for sr in step_results:
        if sr.success:
            out[sr.sample_id] = sr.result
        else:
            logger.warning("[%s] sample %s FAILED: %s", step_name, sr.sample_id, sr.error)
    return out


def _step_summary(step_results: list[SampleResult], step_name: str) -> str:
    """Return a one-line summary of a parallel step's results."""
    total = len(step_results)
    ok = sum(1 for sr in step_results if sr.success and not sr.skipped)
    cached = sum(1 for sr in step_results if sr.skipped)
    failed = sum(1 for sr in step_results if not sr.success)
    return f"  [green]OK[/] {step_name}: {ok} computed, {cached} cached, {failed} failed  (total {total})"


# ===================================================================
# Main pipeline
# ===================================================================


def run_pipeline(config: MedLPConfig) -> Path:
    """Execute the full medicine-likeness pipeline with step-level parallelism."""
    config.ensure_dirs()

    # ------------------------------------------------------------------
    # Step 0: Setup logging
    # ------------------------------------------------------------------
    log_file = config.logs_dir / "medlp.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger("medlp").addHandler(file_handler)

    console_log_path = config.logs_dir / "console.log"
    _console_log_fh = open(console_log_path, "w")  # noqa: SIM115
    file_console = Console(file=_console_log_fh, width=120, force_terminal=False, no_color=True)
    _orig_console_print = console.print

    def _tee_print(*args: object, **kwargs: object) -> None:
        """Mirror console output to both the terminal and the plain-text log."""
        _orig_console_print(*args, **kwargs)  # type: ignore[arg-type]
        file_console.print(*args, **kwargs)  # type: ignore[arg-type]

    console.print = _tee_print  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Banner
    # ------------------------------------------------------------------
    console.print(
        Panel.fit(
            "[bold blue]medlp[/] -- Medicine-Likeness Profiler",
            subtitle="pipeline run (parallel)",
        )
    )
    console.print(f"  Input:   {config.input_dir}")
    console.print(f"  Output:  {config.output_dir}")
    console.print(f"  Species: {config.species}")
    console.print(f"  Log:     {log_file}")

    hw = detect_hardware()
    console.print(f"  CPUs:    {hw['cpus']}")
    if hw["gpus"] > 0:
        console.print(f"  GPUs:    {hw['gpus']} ({', '.join(hw['gpu_names'])})")
    else:
        console.print("  GPUs:    none detected")

    console.print(f"  Workers: max={config.max_workers}, moe={config.moe_workers}, gpu={config.gpu_workers}")
    console.print(f"  GPU:     {'enabled' if config.use_gpu else 'disabled'}")

    if not config.force_rerun and config.output_dir.exists():
        console.print("  [cyan]Resume mode:[/] will skip completed steps. Use --force-rerun to override.")
    if config.force_rerun:
        console.print("  [yellow]Force-rerun:[/] all steps will be recomputed.")
    if config.pdb_input:
        console.print("  [cyan]PDB input mode:[/] skipping structure prediction, extracting sequences from PDBs.")

    # Tool availability
    tools_line: list[str] = []
    tools_line.append("[green]IgBLAST[/]")
    if config.has_moe() and config.use_moe_structure:
        tools_line.append("[green]MOE (structure + descriptors)[/]")
    elif config.has_moe() and not config.skip_moe_descriptors:
        tools_line.append("[green]MOE (descriptors)[/]")
    else:
        tools_line.append("[cyan]ImmuneBuilder[/] + [cyan]FreeSASA/BioPython[/]")
    _use_moe_cdr = False
    tools_line.append(f"[green]ANARCI[/] ({config.numbering_scheme} numbering)")
    tools_line.append("[green]TANGO[/]" if config.has_tango() else "[dim]TANGO (skipped)[/]")
    tools_line.append("[green]NetMHCII[/]" if config.has_netmhcii() else "[dim]NetMHCII (skipped)[/]")
    console.print(f"  Tools:   {' | '.join(tools_line)}")

    # MOE SVL status
    if config.has_moe() and not config.skip_moe_descriptors:
        svl_desc = config.moe_structural_svl
        svl_pdb_desc = config.moe_pdb_descriptors_svl
        console.print(f"  MOE bin: {config.moe_path}")
        console.print(f"  SVL dir: {config.moe_svl_dir}")
        console.print(f"  SVL descriptors (FASTA): {svl_desc or '[red]NOT FOUND[/]'}")
        console.print(f"  SVL descriptors (PDB):   {svl_pdb_desc or '[red]NOT FOUND[/]'}")
        if svl_desc is None or svl_pdb_desc is None:
            console.print("  [bold yellow]Warning:[/] Some MOE SVL files missing in svls/.")
    elif config.has_moe() and config.skip_moe_descriptors:
        console.print(f"  MOE bin: {config.moe_path}  [yellow](SVL scripts disabled by --skip-moe-descriptors)[/]")

    # ------------------------------------------------------------------
    # Step 1: Validate input
    # ------------------------------------------------------------------
    all_samples: list[tuple[str, dict[str, str], Path, Optional[Path]]] = []

    if config.pdb_input:
        console.print("\n[bold]=== Step 1 === Validating PDB files[/]")
        # Extract ALL chains (do NOT require L/H — IgBLAST will identify them)
        pdb_entries = validate_pdb_directory(config.input_dir, require_lh=False)
        if not pdb_entries:
            console.print("[red]  X No valid PDB files found in input directory.[/]")
            raise SystemExit(1)

        for sample_id, raw_sequences, pdb_path in pdb_entries:
            console.print(
                f"  [green]OK[/] {pdb_path.name}: {len(raw_sequences)} chain(s) ({', '.join(raw_sequences.keys())})"
            )

        console.print(f"  Total: [bold]{len(pdb_entries)}[/] PDB file(s)")

        # ---  Step 1b: Identify VH / VL chains via IgBLAST  ---------------
        console.print("\n[bold]=== Step 1b === Identifying VH/VL chains (IgBLAST)[/]")
        # We need the IgBLAST DB early for chain identification
        if config.igblast_db is None:
            _chain_db = ensure_igblast_db(config.data_dir, config.species)
        else:
            _chain_db = config.igblast_db

        for sample_id, raw_sequences, pdb_path in pdb_entries:
            sample_dir = config.samples_dir / sample_id
            struct_dir = sample_dir / "structure"
            struct_dir.mkdir(parents=True, exist_ok=True)
            dest_pdb = struct_dir / f"{sample_id}.pdb"
            if not dest_pdb.exists():
                shutil.copy2(str(pdb_path), str(dest_pdb))

            # Run IgBLAST chain identification
            chain_results = identify_chain_types(
                raw_sequences,
                sample_id,
                db_prefix=_chain_db,
                output_dir=sample_dir / "igblast",
            )
            chain_mapping = select_vh_vl(chain_results, sample_id)

            # Build the labelled sequences dict ({sample}_VH, {sample}_VL)
            labelled_sequences: dict[str, str] = {}
            for chain_id, chain_label in chain_mapping.items():
                key = f"{sample_id}_{chain_label}"
                labelled_sequences[key] = raw_sequences[chain_id]

            # Log chain assignments
            for chain_id, chain_label in chain_mapping.items():
                seq_len = len(raw_sequences[chain_id])
                # Find the matching ChainTypeResult for extra info
                ctr = next((r for r in chain_results if r.chain_id == chain_id), None)
                gene = ctr.top_v_gene if ctr else ""
                console.print(
                    f"  [green]OK[/] {sample_id} chain {chain_id} → {chain_label}  ({seq_len} aa, gene={gene})"
                )

            # Warn about unidentified chains
            identified_ids = set(chain_mapping.keys())
            for chain_id in raw_sequences:
                if chain_id not in identified_ids:
                    console.print(f"  [dim]  {sample_id} chain {chain_id}: not identified as VH/VL — skipped[/]")

            fasta_path = _write_sequences_fasta(sample_id, labelled_sequences, sample_dir)
            all_samples.append((sample_id, labelled_sequences, fasta_path, dest_pdb))

        console.print(f"  Identified: [bold]{len(all_samples)}[/] antibody structure(s)")
    else:
        console.print("\n[bold]=== Step 1 === Validating FASTA files[/]")
        validation_results = validate_directory(config.input_dir)
        if not validation_results:
            console.print("[red]  X No FASTA files found in input directory.[/]")
            raise SystemExit(1)

        all_pairs: list[tuple[str, list]] = []
        for vr in validation_results:
            write_validated(vr, config.validated_dir)
            pairs = split_pairs(vr.paired_records)
            all_pairs.extend(pairs)
            n_seqs = len(vr.paired_records)
            n_failed = len(vr.failed_records)
            console.print(f"  [green]OK[/] {vr.source_file.name}: {n_seqs} sequence(s) validated, {n_failed} failed")

        if not all_pairs:
            console.print("[red]  X No valid VH/VL pairs found. Exiting.[/]")
            raise SystemExit(1)

        for sample_id, records in all_pairs:
            sample_dir = config.samples_dir / sample_id
            fasta_path = _write_pair_fasta(sample_id, records, sample_dir)
            sequences = _extract_sequences(records)
            all_samples.append((sample_id, sequences, fasta_path, None))

        console.print(f"  Total: [bold]{len(all_samples)}[/] antibody pair(s)")

    n_samples = len(all_samples)
    if n_samples == 0:
        console.print("[red]  X No valid samples. Exiting.[/]")
        raise SystemExit(1)

    # ------------------------------------------------------------------
    # Step 2: Ensure IgBLAST database
    # ------------------------------------------------------------------
    console.print("\n[bold]=== Step 2 === Checking IgBLAST germline database[/]")
    if config.pdb_input:
        # Already resolved in Step 1b
        db_prefix = _chain_db  # type: ignore[possibly-undefined]
    elif config.igblast_db is None:
        db_prefix = ensure_igblast_db(config.data_dir, config.species)
    else:
        db_prefix = config.igblast_db
    console.print(f"  [green]OK[/] V-gene DB: {db_prefix}")

    # ------------------------------------------------------------------
    # Create semaphores for resource-limited steps
    # ------------------------------------------------------------------
    manager = multiprocessing.Manager()
    gpu_sem = manager.BoundedSemaphore(config.gpu_workers) if config.use_gpu else None
    moe_sem = manager.BoundedSemaphore(config.moe_workers) if config.has_moe() else None

    samples_dir_str = str(config.samples_dir)
    db_prefix_str = str(db_prefix)
    force = config.force_rerun

    igblast_workers = min(config.max_workers, n_samples)
    igblast_threads = max(1, hw["cpus"] // max(igblast_workers, 1))

    # Per-step result tracking for failure summary
    struct_results_list: list[SampleResult] = []
    tango_results_list: list[SampleResult] = []
    netmhcii_results_list: list[SampleResult] = []

    total_steps = 8
    step_counter = 2

    # ------------------------------------------------------------------
    # Phase A: IgBLAST humanness (parallel)
    # ------------------------------------------------------------------
    step_counter += 1
    console.print(f"\n[bold]=== Step {step_counter}/{total_steps} === IgBLAST humanness[/]")
    igblast_items = [
        (
            sid,
            str(fasta),
            db_prefix_str,
            samples_dir_str,
            config.num_alignments,
            config.evalue,
            igblast_threads,
            force,
        )
        for sid, _seq, fasta, _pdb in all_samples
    ]
    igblast_results_list = run_step_parallel(
        worker_igblast,
        igblast_items,
        max_workers=config.max_workers,
        step_name="IgBLAST",
    )
    igblast_map = _collect_results(igblast_results_list, "IgBLAST")
    console.print(_step_summary(igblast_results_list, "IgBLAST"))

    # Report per-sample humanness scores
    for sr in igblast_results_list:
        if sr.success and sr.result is not None:
            ig = sr.result
            h_light = f"{ig.humanness_light:.1f}%" if not np.isnan(ig.humanness_light) else "n/a"
            h_heavy = f"{ig.humanness_heavy:.1f}%" if not np.isnan(ig.humanness_heavy) else "n/a"
            console.print(f"  {sr.sample_id}: VL humanness={h_light}  VH humanness={h_heavy}")

    # ------------------------------------------------------------------
    # Phase B: 3D Structure (parallel, GPU/MOE-semaphored)
    # ------------------------------------------------------------------
    pdb_map: dict[str, Optional[Path]] = {}

    if config.pdb_input:
        step_counter += 1
        console.print(f"\n[bold]=== Step {step_counter}/{total_steps} === Structure (skipped -- PDB input mode)[/]")
        for sid, _seq, _fasta, pdb_path in all_samples:
            pdb_map[sid] = pdb_path
        console.print(f"  [green]OK[/] {n_samples} PDB structure(s) from input")
    else:
        step_counter += 1
        use_moe_struct = config.use_moe_structure and config.has_moe()
        struct_tool = "MOE moebatch" if use_moe_struct else "ImmuneBuilder (ABodyBuilder2)"

        if use_moe_struct:
            struct_workers = min(config.max_workers, config.moe_workers)
        elif config.use_gpu:
            struct_workers = min(config.max_workers, config.gpu_workers)
        else:
            struct_workers = config.max_workers

        console.print(
            f"\n[bold]=== Step {step_counter}/{total_steps} === "
            f"3D Structure [{struct_tool}] (workers={struct_workers})[/]"
        )

        structure_svl_str = str(config.moe_structural_svl) if use_moe_struct and config.moe_structural_svl else None
        struct_items = [
            (
                sid,
                str(fasta),
                samples_dir_str,
                config.moe_path,
                use_moe_struct,
                structure_svl_str,
                force,
            )
            for sid, _seq, fasta, _pdb in all_samples
        ]
        struct_results_list = run_step_parallel(
            worker_structure,
            struct_items,
            max_workers=struct_workers,
            step_name="Structure",
            initializer=_init_semaphores,
            initargs=(gpu_sem, moe_sem),
        )
        struct_map_raw = _collect_results(struct_results_list, "Structure")
        for sid, val in struct_map_raw.items():
            pdb_map[sid] = Path(val) if val else None
        console.print(_step_summary(struct_results_list, "Structure"))

        # Warn immediately about structure failures (critical for descriptors)
        struct_failures = [sr for sr in struct_results_list if not sr.success]
        if struct_failures:
            console.print(
                f"  [bold red]WARNING:[/] {len(struct_failures)} sample(s) "
                "failed structure generation — structural descriptors will "
                "be unavailable for these samples:"
            )
            for sf in struct_failures:
                last_line = sf.error.strip().splitlines()[-1] if sf.error else "unknown"
                console.print(f"    [red]X[/] {sf.sample_id}: {last_line}")

    # ------------------------------------------------------------------
    # Phase C: Structural descriptors (parallel)
    # ------------------------------------------------------------------
    # Use MOE for descriptors by default whenever MOE is available,
    # unless the user explicitly passes --skip-moe-descriptors.
    #
    # SVL selection:
    #   - MOE models structure too (use_moe_structure) → structural_descriptors.svl (FASTA in)
    #   - Otherwise (ImmuneBuilder or user PDB)         → descriptors_from_pdb.svl  (PDB in)
    use_moe_desc = config.has_moe() and not config.skip_moe_descriptors
    # Do we already have PDBs (from ImmuneBuilder or user-provided)?
    use_moe_struct = config.use_moe_structure and config.has_moe()
    have_pdbs = config.pdb_input or not use_moe_struct
    desc_workers = min(config.max_workers, config.moe_workers) if use_moe_desc else config.max_workers
    step_counter += 1

    if use_moe_desc:
        if have_pdbs:
            _desc_tool = "[green]MOE[/] descriptors_from_pdb.svl"
        else:
            _desc_tool = "[green]MOE[/] structural_descriptors.svl"
    else:
        _desc_tool = "[cyan]FreeSASA[/] + [cyan]BioPython[/] + [cyan]propka[/]"

    console.print(
        f"\n[bold]=== Step {step_counter}/{total_steps} === "
        f"Structural descriptors[/]  ({_desc_tool}, workers={desc_workers})"
    )

    # Resolve the SVL protocol path: pick the right SVL for the input mode
    if use_moe_desc:
        if have_pdbs:
            _svl_obj = config.moe_pdb_descriptors_svl
        else:
            _svl_obj = config.moe_structural_svl
        structural_svl_str: Optional[str] = str(_svl_obj) if _svl_obj else None
    else:
        structural_svl_str = None

    desc_items = []
    for sid, _seq, fasta, _pdb in all_samples:
        pdb = pdb_map.get(sid)
        desc_items.append(
            (
                sid,
                str(pdb) if pdb else "",
                samples_dir_str,
                force,
                use_moe_desc,
                config.moe_path if use_moe_desc else None,
                str(fasta) if fasta else None,
                structural_svl_str,
                have_pdbs,  # True when PDB already exists
            )
        )
    desc_results_list = run_step_parallel(
        worker_descriptors,
        desc_items,
        max_workers=desc_workers,
        step_name="Descriptors",
        initializer=_init_semaphores,
        initargs=(gpu_sem, moe_sem),
    )
    desc_map = _collect_results(desc_results_list, "Descriptors")
    console.print(_step_summary(desc_results_list, "Descriptors"))

    # ------------------------------------------------------------------
    # Phase D: CDR annotation (parallel)
    # ------------------------------------------------------------------
    # Use ANARCI for CDR annotation in all modes so sequence-only liability
    # scoring remains identical regardless of descriptor backend.
    use_moe_cdr = False
    cdr_workers = config.max_workers
    _scheme = config.numbering_scheme
    _cdr_tool = f"[cyan]ANARCI[/] ({_scheme} numbering)"
    step_counter += 1
    console.print(
        f"\n[bold]=== Step {step_counter}/{total_steps} === CDR annotation[/]  ({_cdr_tool}, workers={cdr_workers})"
    )

    # Resolve CDR SVL protocol path once
    cdr_svl_str: Optional[str] = str(config.moe_cdr_svl) if use_moe_cdr and config.moe_cdr_svl else None

    cdr_items = [
        (
            sid,
            seq,
            str(fasta),
            samples_dir_str,
            force,
            use_moe_cdr,
            config.moe_path if use_moe_cdr else None,
            cdr_svl_str,
            _scheme,
        )
        for sid, seq, fasta, _pdb in all_samples
    ]
    cdr_results_list = run_step_parallel(
        worker_cdr,
        cdr_items,
        max_workers=cdr_workers,
        step_name="CDR",
        initializer=_init_semaphores,
        initargs=(gpu_sem, moe_sem),
    )
    cdr_map = _collect_results(cdr_results_list, "CDR")
    console.print(_step_summary(cdr_results_list, "CDR"))

    # ------------------------------------------------------------------
    # Phase E: TANGO aggregation (parallel, optional)
    # ------------------------------------------------------------------
    tango_map: dict[str, Optional[TangoResult]] = {}
    step_counter += 1
    console.print(f"\n[bold]=== Step {step_counter}/{total_steps} === Aggregation propensity[/]")

    if config.has_tango():
        tango_items = [
            (sid, str(fasta), config.tango_path, config.tango_options or "", samples_dir_str, force)
            for sid, _seq, fasta, _pdb in all_samples
        ]
        tango_results_list = run_step_parallel(
            worker_tango,
            tango_items,
            max_workers=config.max_workers,
            step_name="TANGO",
        )
        tango_map = _collect_results(tango_results_list, "TANGO")
        console.print(_step_summary(tango_results_list, "TANGO"))
    else:
        console.print("  [dim]Skipped -- TANGO not available[/]")
        for sid, *_ in all_samples:
            tango_map[sid] = None

    # ------------------------------------------------------------------
    # Phase F: NetMHCII immunogenicity (parallel, optional)
    # ------------------------------------------------------------------
    netmhcii_map: dict[str, Optional[NetMHCIIResult]] = {}
    step_counter += 1
    console.print(f"\n[bold]=== Step {step_counter}/{total_steps} === Immunogenicity prediction[/]")

    if config.has_netmhcii():
        hla_str = str(config.hla_alleles) if config.hla_alleles else None
        netmhcii_items = [
            (
                sid,
                str(fasta),
                config.netmhcii_path,
                samples_dir_str,
                force,
                hla_str,
                config.netmhcii_method,
                config.netmhcii_lengths,
                config.rank_filter,
            )
            for sid, _seq, fasta, _pdb in all_samples
        ]
        netmhcii_results_list = run_step_parallel(
            worker_netmhcii,
            netmhcii_items,
            max_workers=config.max_workers,
            step_name="NetMHCII",
        )
        netmhcii_map = _collect_results(netmhcii_results_list, "NetMHCII")
        console.print(_step_summary(netmhcii_results_list, "NetMHCII"))
    else:
        console.print("  [dim]Skipped -- NetMHCII not available[/]")
        for sid, *_ in all_samples:
            netmhcii_map[sid] = None

    # ------------------------------------------------------------------
    # Phase G: Scoring (parallel)
    # ------------------------------------------------------------------
    console.print("\n[bold]=== Scoring ===[/]")

    score_items = []
    for sid, seq, fasta, _pdb in all_samples:
        desc_obj = desc_map.get(sid, StructuralDescriptors())
        desc_dict = (
            desc_obj.to_dict() if isinstance(desc_obj, StructuralDescriptors) else StructuralDescriptors().to_dict()
        )

        cdr_obj = cdr_map.get(sid, PairCDRAnnotation())
        cdr_light_dict = None
        cdr_heavy_dict = None
        if isinstance(cdr_obj, PairCDRAnnotation):
            if cdr_obj.light:
                cdr_light_dict = {
                    "chain_name": cdr_obj.light.chain_name,
                    "chain_type": cdr_obj.light.chain_type,
                    "CDR1": cdr_obj.light.CDR1,
                    "CDR2": cdr_obj.light.CDR2,
                    "CDR3": cdr_obj.light.CDR3,
                }
            if cdr_obj.heavy:
                cdr_heavy_dict = {
                    "chain_name": cdr_obj.heavy.chain_name,
                    "chain_type": cdr_obj.heavy.chain_type,
                    "CDR1": cdr_obj.heavy.CDR1,
                    "CDR2": cdr_obj.heavy.CDR2,
                    "CDR3": cdr_obj.heavy.CDR3,
                }

        ig_obj = igblast_map.get(sid, IgBlastResult())
        ig_dict = {
            "humanness_light": ig_obj.humanness_light,
            "humanness_heavy": ig_obj.humanness_heavy,
            "germline_light": ig_obj.germline_light,
            "germline_heavy": ig_obj.germline_heavy,
            "average_humanness": ig_obj.average_humanness,
        }

        tango_obj = tango_map.get(sid)
        tango_dict = tango_obj.to_dict() if isinstance(tango_obj, TangoResult) else None

        netmhcii_csv: Optional[str] = None
        nmr = netmhcii_map.get(sid)
        if isinstance(nmr, NetMHCIIResult) and not nmr.is_empty:
            nm_csv = config.samples_dir / sid / "netmhcii" / sid / f"{sid}.netmhcii_filtered.csv"
            if nm_csv.is_file():
                netmhcii_csv = str(nm_csv)

        score_items.append(
            (
                sid,
                seq,
                desc_dict,
                cdr_light_dict,
                cdr_heavy_dict,
                ig_dict,
                tango_dict,
                netmhcii_csv,
                samples_dir_str,
                force,
            )
        )

    score_results_list = run_step_parallel(
        worker_score,
        score_items,
        max_workers=config.max_workers,
        step_name="Score",
    )
    score_map = _collect_results(score_results_list, "Score")
    console.print(_step_summary(score_results_list, "Score"))

    # ------------------------------------------------------------------
    # Concatenate
    # ------------------------------------------------------------------
    console.print("\n[bold]=== Concatenate & Normalize ===[/]")
    scored_dfs: list[pd.DataFrame] = []
    for sid, *_ in all_samples:
        df = score_map.get(sid)
        if isinstance(df, pd.DataFrame) and not df.empty:
            scored_dfs.append(df)

    if not scored_dfs:
        console.print("[red]  X No samples were scored successfully.[/]")
        console.print = _orig_console_print  # type: ignore[assignment]
        _console_log_fh.close()
        raise SystemExit(1)

    combined = pd.concat(scored_dfs, ignore_index=True)
    concat_path = config.results_dir / "newScoredAntibodies.csv"
    combined.to_csv(concat_path, index=False)
    console.print(f"  [green]OK[/] Concatenated {len(scored_dfs)} sample(s) -> {concat_path.name}")

    # ------------------------------------------------------------------
    # Normalize
    # ------------------------------------------------------------------
    from medlp.normalize import normalize_antibodies

    if config.marketed_scores is not None:
        console.print(f"  Normalizing against marketed reference: {config.marketed_scores}")
        norm_path = normalize_antibodies(concat_path, config.marketed_scores, config.results_dir)
        console.print(f"  [green]OK[/] Normalized: {norm_path}")
    elif config.generate_reference:
        console.print("  Self-normalizing ...")
        norm_path = normalize_antibodies(concat_path, None, config.results_dir)
        console.print(f"  [green]OK[/] Normalized: {norm_path}")
    else:
        norm_path = concat_path
        console.print("  [yellow]Warning[/] No marketed-scores reference -- skipping normalization")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    console.print()
    # Read the normalized CSV to get scores and class
    norm_df = pd.read_csv(norm_path) if norm_path.exists() else combined

    table = Table(title="Pipeline Summary", show_lines=False)
    table.add_column("Sample", style="bold")
    table.add_column("Hum.(%)", justify="right")
    table.add_column("Liab", justify="right")
    table.add_column("Agg", justify="right")
    table.add_column("Immuno", justify="right")
    table.add_column("BSA", justify="right")
    table.add_column("pI(3D)", justify="right")
    table.add_column("HI", justify="right")
    table.add_column("RM", justify="right")
    table.add_column("RP", justify="right")
    table.add_column("Seq", justify="right")
    table.add_column("Struct", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Class", justify="right")
    for _, row in norm_df.iterrows():
        cls_val = row.get("class", np.nan)
        cls_str = str(int(cls_val)) if not np.isnan(cls_val) else "--"
        table.add_row(
            str(row.get("name", "")),
            _fmt(row.get("average_humanness", np.nan), 1),
            (str(int(row.get("chem_liabilities", 0))) if not np.isnan(row.get("chem_liabilities", np.nan)) else "--"),
            _fmt(row.get("total_agg", np.nan), 1),
            _fmt(row.get("total_immuno", np.nan), 1),
            _fmt(row.get("BSA_LC_HC", np.nan), 0),
            _fmt(row.get("pro_pI_3D", np.nan), 2),
            _fmt(row.get("HI", np.nan), 3),
            _fmt(row.get("dip_hyd_ratio", np.nan), 2),
            _fmt(row.get("patch_ratio", np.nan), 2),
            _fmt(row.get("seq_score", np.nan), 2),
            _fmt(row.get("structure_score", np.nan), 2),
            _fmt(row.get("total_score", np.nan), 2),
            cls_str,
        )
    console.print(table)

    # Failure summary
    all_failures: list[tuple[str, str, str]] = []
    for step_name, results_list in [
        ("IgBLAST", igblast_results_list),
        ("Structure", struct_results_list),
        ("Descriptors", desc_results_list),
        ("CDR", cdr_results_list),
        ("TANGO", tango_results_list),
        ("NetMHCII", netmhcii_results_list),
        ("Score", score_results_list),
    ]:
        for sr in results_list:
            if not sr.success:
                all_failures.append((sr.sample_id, step_name, sr.error or "unknown error"))

    if all_failures:
        console.print(f"\n[bold red]WARNING: {len(all_failures)} failure(s):[/]")
        for sid, step, err in all_failures[:20]:
            first_line = err.strip().splitlines()[-1] if err else "unknown"
            console.print(f"  [red]X[/] {sid} @ {step}: {first_line}")
        if len(all_failures) > 20:
            console.print(f"  ... and {len(all_failures) - 20} more")
        console.print(
            f"\n[bold yellow]Pipeline finished with {len(all_failures)} failure(s).[/]  Results: {config.results_dir}"
        )
    else:
        console.print(f"\n[bold green]Pipeline complete![/]  Results: {config.results_dir}")

    # Flush and close
    console.print = _orig_console_print  # type: ignore[assignment]
    _console_log_fh.close()

    return norm_path
