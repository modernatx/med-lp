"""Picklable worker functions for each pipeline step.

Each function follows the contract:
  - First argument is ``sample_id`` (str).
  - Returns a :class:`~medlp.parallel.SampleResult`.
  - Checks the checkpoint **before** doing real work (unless ``force_rerun``).
  - Catches its own errors so the Pool never crashes.

All functions are **top-level** (required for ``multiprocessing`` pickling).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from medlp.parallel import SampleResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level globals set by pool initializer
# ---------------------------------------------------------------------------
_gpu_semaphore: Any = None
_moe_semaphore: Any = None


def _init_semaphores(gpu_sem: Any = None, moe_sem: Any = None) -> None:
    """Pool initializer — stash semaphores in module globals."""
    global _gpu_semaphore, _moe_semaphore
    _gpu_semaphore = gpu_sem
    _moe_semaphore = moe_sem


# ---------------------------------------------------------------------------
# IgBLAST worker
# ---------------------------------------------------------------------------


def worker_igblast(
    sample_id: str,
    fasta_path: str,
    db_prefix: str,
    samples_dir: str,
    num_alignments: int,
    evalue: float,
    num_threads: int,
    force_rerun: bool,
) -> SampleResult:
    """Run IgBLAST humanness scoring for one sample."""
    from medlp.checkpoint import is_step_complete, load_igblast_result
    from medlp.igblast import run_igblast

    sd = Path(samples_dir)
    if not force_rerun and is_step_complete("igblast", sample_id, sd):
        result = load_igblast_result(sample_id, sd)
        return SampleResult(sample_id=sample_id, success=True, skipped=True, result=result)

    sample_dir = sd / sample_id
    igblast_result = run_igblast(
        Path(fasta_path),
        db_prefix=Path(db_prefix),
        num_alignments=num_alignments,
        evalue=evalue,
        num_threads=num_threads,
        output_dir=sample_dir / "igblast",
    )
    return SampleResult(sample_id=sample_id, success=True, result=igblast_result)


# ---------------------------------------------------------------------------
# Structure worker
# ---------------------------------------------------------------------------


def worker_structure(
    sample_id: str,
    fasta_path: str,
    samples_dir: str,
    moe_path: Optional[str],
    use_moe: bool,
    svl_protocol: Optional[str],
    force_rerun: bool,
) -> SampleResult:
    """Build 3D antibody structure for one sample."""
    from medlp.checkpoint import is_step_complete, load_structure_path
    from medlp.structure import build_structure

    sd = Path(samples_dir)
    if not force_rerun and is_step_complete("structure", sample_id, sd):
        pdb = load_structure_path(sample_id, sd)
        return SampleResult(sample_id=sample_id, success=True, skipped=True, result=str(pdb) if pdb else None)

    sample_dir = sd / sample_id

    # Acquire GPU semaphore for ImmuneBuilder
    sem = _gpu_semaphore if not use_moe else _moe_semaphore
    if sem is not None:
        sem.acquire()
    try:
        pdb_path = build_structure(
            Path(fasta_path),
            sample_dir / "structure",
            sample_id,
            moe_path=moe_path,
            use_moe=use_moe,
            svl_protocol=Path(svl_protocol) if svl_protocol else None,
        )
    finally:
        if sem is not None:
            sem.release()

    return SampleResult(sample_id=sample_id, success=True, result=str(pdb_path))


# ---------------------------------------------------------------------------
# Descriptors worker
# ---------------------------------------------------------------------------


def worker_descriptors(
    sample_id: str,
    pdb_path: str,
    samples_dir: str,
    force_rerun: bool,
    use_moe: bool = False,
    moe_path: Optional[str] = None,
    fasta_path: Optional[str] = None,
    svl_protocol: Optional[str] = None,
    pdb_input: bool = False,
) -> SampleResult:
    """Compute structural descriptors for one sample.

    Parameters
    ----------
    sample_id : str
        Sample identifier.
    pdb_path : str
        Path to the PDB structure file (may be empty string if not available).
    samples_dir : str
        Root directory containing per-sample subdirectories.
    force_rerun : bool
        If ``True``, skip checkpoint and recompute even if results exist.
    use_moe : bool
        If ``True``, use MOE for descriptor calculation.
    moe_path : Optional[str]
        Path to the ``moebatch`` executable.  Required when *use_moe* is True.
    fasta_path : Optional[str]
        Path to the FASTA file.  Used as MOE input when *pdb_input* is False.
    svl_protocol : Optional[str]
        Absolute path to the SVL protocol. When *pdb_input* is True this
        should point to ``descriptors_from_pdb.svl``; otherwise to
        ``structural_descriptors.svl``.
    pdb_input : bool
        When True the PDB already exists (user-provided or generated by
        ImmuneBuilder) and MOE receives it directly via
        ``descriptors_from_pdb.svl``.

    Returns
    -------
    SampleResult
        Contains a :class:`~medlp.descriptors.StructuralDescriptors` instance
        in the ``result`` field on success.
    """
    from medlp.checkpoint import is_step_complete, load_descriptors
    from medlp.descriptors import StructuralDescriptors, compute_descriptors

    sd = Path(samples_dir)
    if not force_rerun and is_step_complete("descriptors", sample_id, sd):
        desc = load_descriptors(sample_id, sd)
        return SampleResult(sample_id=sample_id, success=True, skipped=True, result=desc)

    import pandas as pd

    sample_dir = sd / sample_id

    if use_moe and moe_path and svl_protocol:
        sem = _moe_semaphore
        if sem is not None:
            sem.acquire()
        try:
            from medlp.moe import run_moe_properties

            svl_path = Path(svl_protocol)

            # When pdb_input is True we already have a PDB (user-provided
            # or ImmuneBuilder) — pass it directly to MOE.
            moe_pdb = Path(pdb_path) if pdb_input and pdb_path else None
            moe_fasta = Path(fasta_path) if fasta_path else Path(pdb_path)

            logger.info(
                "MOE descriptors for %s  moe=%s  svl=%s  pdb_input=%s",
                sample_id,
                moe_path,
                svl_path,
                pdb_input,
            )
            moe_df, _ = run_moe_properties(
                moe_fasta,
                sample_id,
                moe_path,
                svl_path,
                sample_dir / "descriptors",
                pdb_path=moe_pdb,
            )
            row = moe_df.iloc[0]
            desc = StructuralDescriptors(
                BSA_LC_HC=row.get("BSA_LC_HC", float("nan")),
                pro_pI_3D=row.get("pro_pI_3D", float("nan")),
                pro_dipole_moment=row.get("pro_dipole_moment", float("nan")),
                pro_hyd_moment=row.get("pro_hyd_moment", float("nan")),
                pro_patch_hyd=row.get("pro_patch_hyd", float("nan")),
                dip_hyd_ratio=row.get("dip_hyd_ratio", float("nan")),
                patch_ratio=row.get("patch_ratio", float("nan")),
                HI=row.get("HI", float("nan")),
            )
        finally:
            if sem is not None:
                sem.release()
    elif pdb_path:
        desc = compute_descriptors(Path(pdb_path))
    else:
        return SampleResult(
            sample_id=sample_id,
            success=False,
            error=(
                "No PDB structure available — structure generation may have "
                "failed.  Ensure ImmuneBuilder is installed (pixi install) or "
                "provide pre-built PDB files via run-from-pdb."
            ),
        )

    # Save descriptors CSV
    desc_dir = sample_dir / "descriptors"
    desc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([desc.to_dict()]).to_csv(desc_dir / f"{sample_id}.descriptors.csv", index=False)

    return SampleResult(sample_id=sample_id, success=True, result=desc)


# ---------------------------------------------------------------------------
# CDR worker
# ---------------------------------------------------------------------------


def worker_cdr(
    sample_id: str,
    sequences_dict: dict[str, str],
    fasta_path: str,
    samples_dir: str,
    force_rerun: bool,
    use_moe: bool = False,
    moe_path: Optional[str] = None,
    svl_protocol: Optional[str] = None,
    numbering_scheme: str = "chothia",
) -> SampleResult:
    """Annotate CDR regions for one sample.

    Parameters
    ----------
    sample_id : str
        Sample identifier.
    sequences_dict : dict[str, str]
        Mapping of sequence names to amino-acid strings.
    fasta_path : str
        Path to the FASTA file for MOE-based annotation.
    samples_dir : str
        Root directory containing per-sample subdirectories.
    force_rerun : bool
        If ``True``, skip checkpoint and recompute even if results exist.
    use_moe : bool
        If ``True``, use MOE for CDR annotation.
    moe_path : Optional[str]
        Path to the ``moebatch`` executable.  Required when *use_moe* is True.
    svl_protocol : Optional[str]
        Absolute path to ``sequence_annotations.svl``. Required when
        *use_moe* is True.
    numbering_scheme : str
        ANARCI numbering scheme (chothia, imgt, kabat, martin).

    Returns
    -------
    SampleResult
        Contains a :class:`~medlp.cdr.PairCDRAnnotation` instance
        in the ``result`` field on success.
    """
    from medlp.cdr import annotate_cdrs
    from medlp.checkpoint import is_step_complete, load_cdr_annotation

    sd = Path(samples_dir)
    if not force_rerun and is_step_complete("cdr", sample_id, sd):
        cdr_ann = load_cdr_annotation(sample_id, sd)
        return SampleResult(sample_id=sample_id, success=True, skipped=True, result=cdr_ann)

    sample_dir = sd / sample_id

    sem = _moe_semaphore if use_moe else None
    if sem is not None:
        sem.acquire()
    try:
        svl_path = Path(svl_protocol) if svl_protocol else None
        logger.info(
            "CDR annotation for %s  use_moe=%s  moe=%s  svl=%s",
            sample_id,
            use_moe,
            moe_path,
            svl_path,
        )
        cdr_ann = annotate_cdrs(
            sample_id,
            sequences_dict,
            moe_path=moe_path if use_moe else None,
            svl_protocol=svl_path,
            use_moe=use_moe,
            fasta_path=Path(fasta_path),
            output_dir=sample_dir / "cdr",
            scheme=numbering_scheme,
        )
    finally:
        if sem is not None:
            sem.release()

    # If MOE returned empty, try ANARCI fallback
    _has_any = False
    for chain_obj in (cdr_ann.light, cdr_ann.heavy):
        if chain_obj and any(getattr(chain_obj, r, "") for r in ("CDR1", "CDR2", "CDR3")):
            _has_any = True
            break
    if not _has_any and use_moe:
        logger.warning(
            "MOE CDR annotation returned empty for %s — falling back to ANARCI",
            sample_id,
        )
        cdr_ann = annotate_cdrs(
            sample_id,
            sequences_dict,
            moe_path=None,
            use_moe=False,
            fasta_path=Path(fasta_path),
            output_dir=sample_dir / "cdr",
            scheme=numbering_scheme,
        )

    return SampleResult(sample_id=sample_id, success=True, result=cdr_ann)


# ---------------------------------------------------------------------------
# TANGO worker
# ---------------------------------------------------------------------------


def worker_tango(
    sample_id: str,
    fasta_path: str,
    tango_path: str,
    tango_options: str,
    samples_dir: str,
    force_rerun: bool,
) -> SampleResult:
    """Run TANGO aggregation for one sample."""
    from medlp.checkpoint import is_step_complete, load_tango_result
    from medlp.tango import run_tango

    sd = Path(samples_dir)
    if not force_rerun and is_step_complete("tango", sample_id, sd):
        result = load_tango_result(sample_id, sd)
        return SampleResult(sample_id=sample_id, success=True, skipped=True, result=result)

    sample_dir = sd / sample_id
    tango_result = run_tango(
        Path(fasta_path),
        sample_id,
        tango_path,
        sample_dir / "tango",
        tango_options=tango_options or None,
    )
    return SampleResult(sample_id=sample_id, success=True, result=tango_result)


# ---------------------------------------------------------------------------
# NetMHCII worker
# ---------------------------------------------------------------------------


def worker_netmhcii(
    sample_id: str,
    fasta_path: str,
    netmhcii_path: str,
    samples_dir: str,
    force_rerun: bool,
    hla_alleles: Optional[str],
    method: str,
    lengths: int,
    rank_filter: float,
) -> SampleResult:
    """Run NetMHCII immunogenicity prediction for one sample."""
    from medlp.checkpoint import is_step_complete, load_netmhcii_result
    from medlp.netmhcii import run_netmhcii

    sd = Path(samples_dir)
    if not force_rerun and is_step_complete("netmhcii", sample_id, sd):
        result = load_netmhcii_result(sample_id, sd)
        return SampleResult(sample_id=sample_id, success=True, skipped=True, result=result)

    sample_dir = sd / sample_id
    netmhcii_result = run_netmhcii(
        Path(fasta_path),
        sample_id,
        netmhcii_path,
        sample_dir / "netmhcii",
        alleles_path=Path(hla_alleles) if hla_alleles else None,
        method=method,
        lengths=lengths,
        rank_filter=rank_filter,
    )
    return SampleResult(sample_id=sample_id, success=True, result=netmhcii_result)


# ---------------------------------------------------------------------------
# Score worker
# ---------------------------------------------------------------------------


def worker_score(
    sample_id: str,
    sequences_dict: dict[str, str],
    descriptors_dict: dict[str, float],
    cdr_light_dict: Optional[dict[str, str]],
    cdr_heavy_dict: Optional[dict[str, str]],
    igblast_dict: dict[str, Any],
    tango_dict: Optional[dict[str, float]],
    netmhcii_filtered_csv: Optional[str],
    samples_dir: str,
    force_rerun: bool,
) -> SampleResult:
    """Score one antibody by integrating all step results."""
    import numpy as np
    import pandas as pd

    from medlp.cdr import CDRAnnotation, PairCDRAnnotation
    from medlp.checkpoint import is_step_complete, load_scored_dataframe
    from medlp.descriptors import StructuralDescriptors
    from medlp.igblast import IgBlastResult
    from medlp.netmhcii import NetMHCIIResult
    from medlp.score import score_antibody
    from medlp.tango import TangoResult

    sd = Path(samples_dir)
    if not force_rerun and is_step_complete("score", sample_id, sd):
        df = load_scored_dataframe(sample_id, sd)
        return SampleResult(sample_id=sample_id, success=True, skipped=True, result=df)

    # Reconstruct typed objects from dicts
    desc = StructuralDescriptors(**descriptors_dict)

    cdr_ann = PairCDRAnnotation()
    if cdr_light_dict:
        cdr_ann.light = CDRAnnotation(**cdr_light_dict)
    if cdr_heavy_dict:
        cdr_ann.heavy = CDRAnnotation(**cdr_heavy_dict)

    igblast_result = IgBlastResult(
        humanness_light=igblast_dict.get("humanness_light", np.nan),
        humanness_heavy=igblast_dict.get("humanness_heavy", np.nan),
        germline_light=igblast_dict.get("germline_light", ""),
        germline_heavy=igblast_dict.get("germline_heavy", ""),
        average_humanness=igblast_dict.get("average_humanness", np.nan),
    )

    tango_result: Optional[TangoResult] = None
    if tango_dict is not None:
        tango_result = TangoResult(
            heavy_agg=tango_dict.get("heavy_agg", np.nan),
            light_agg=tango_dict.get("light_agg", np.nan),
        )

    netmhcii_result: Optional[NetMHCIIResult] = None
    if netmhcii_filtered_csv is not None:
        try:
            ndf = pd.read_csv(netmhcii_filtered_csv)
            netmhcii_result = NetMHCIIResult(filtered_df=ndf)
        except Exception:
            pass

    scored = score_antibody(
        sample_id,
        sequences_dict,
        desc,
        cdr_ann,
        igblast_result,
        tango_result,
        netmhcii_result,
    )
    scored_df = scored.to_dataframe()

    # Save per-sample scored CSV
    scored_dir = sd / sample_id / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(scored_dir / f"{sample_id}.scored.csv", index=False)

    return SampleResult(sample_id=sample_id, success=True, result=scored_df)
