"""Parallel execution engine for step-level parallelism.

Provides hardware detection, a generic parallel step executor built on
``multiprocessing.Pool``, and the ``SampleResult`` dataclass used by all
worker functions.
"""

from __future__ import annotations

import logging
import os
import traceback
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------


def detect_hardware() -> dict[str, Any]:
    """Detect available CPUs and GPUs.

    Returns a dict with keys:
      - ``cpus``  (int): number of logical CPU cores
      - ``gpus``  (int): number of CUDA-capable GPUs (0 if torch unavailable)
      - ``gpu_names`` (list[str]): names of each GPU device
    """
    cpus = os.cpu_count() or 1

    gpus = 0
    gpu_names: list[str] = []
    try:
        import torch  # type: ignore[import-untyped]

        if torch.cuda.is_available():
            gpus = torch.cuda.device_count()
            gpu_names = [torch.cuda.get_device_name(i) for i in range(gpus)]
    except ImportError:
        pass

    return {"cpus": cpus, "gpus": gpus, "gpu_names": gpu_names}


# ---------------------------------------------------------------------------
# SampleResult — return type from every worker
# ---------------------------------------------------------------------------


@dataclass
class SampleResult:
    """Outcome of processing a single sample in one pipeline step.

    Attributes
    ----------
    sample_id : str
        The sample that was processed.
    success : bool
        ``True`` if the step completed without error.
    skipped : bool
        ``True`` if the result was loaded from a prior checkpoint.
    result : Any
        The step-specific payload (e.g. ``IgBlastResult``, ``Path`` to PDB, …).
    error : Optional[str]
        Traceback / error message when ``success`` is ``False``.
    """

    sample_id: str = ""
    success: bool = True
    skipped: bool = False
    result: Any = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Progress callback helper (used via multiprocessing Manager)
# ---------------------------------------------------------------------------


def _default_progress_callback(done: int, total: int, cached: int, failed: int, step: str) -> None:  # pragma: no cover
    """Fallback progress callback that logs to the module logger."""
    logger.info("[%s] %d/%d (cached: %d, failed: %d)", step, done, total, cached, failed)


# ---------------------------------------------------------------------------
# Generic parallel step executor
# ---------------------------------------------------------------------------


def _worker_wrapper(args: tuple) -> SampleResult:
    """Unpack arguments and call the actual worker function.

    Expected *args* layout::

        (func, func_args_tuple)

    We catch all exceptions so that the Pool never loses a result.
    """
    func: Callable[..., SampleResult]
    func_args: tuple
    func, func_args = args

    try:
        return func(*func_args)
    except Exception:
        # Determine sample_id from the first argument (convention).
        sample_id = func_args[0] if func_args else "unknown"
        tb = traceback.format_exc()
        logger.error("Worker failed for sample %s:\n%s", sample_id, tb)
        return SampleResult(
            sample_id=str(sample_id),
            success=False,
            error=tb,
        )


def run_step_parallel(
    func: Callable[..., SampleResult],
    items: list[tuple],
    *,
    max_workers: int = 1,
    step_name: str = "step",
    initializer: Optional[Callable] = None,
    initargs: tuple = (),
) -> list[SampleResult]:
    """Execute *func* for every item in *items* using a ``multiprocessing.Pool``.

    Parameters
    ----------
    func : Callable[..., SampleResult]
        A **picklable** top-level function.  Its first positional argument
        must be ``sample_id`` (used for error reporting).  Must return a
        :class:`SampleResult`.
    items : list[tuple]
        List of argument tuples — one per sample.  Each tuple is unpacked as
        ``func(*args_tuple)``.
    max_workers : int
        Pool size.
    step_name : str
        Human-readable label for logging (e.g. ``"IgBLAST"``).
    initializer : Optional[Callable]
        Optional pool initializer (e.g. to install a GPU semaphore).
    initargs : tuple
        Arguments for *initializer*.

    Returns
    -------
    list[SampleResult]
        One result per input item (order may differ).
    """
    total = len(items)
    if total == 0:
        return []

    # Clamp workers to the number of items (no point having idle workers)
    effective_workers = min(max_workers, total)

    results: list[SampleResult] = []
    done = 0
    cached = 0
    failed = 0

    # Wrap each call so we can catch exceptions at the top level
    wrapped = [(func, args) for args in items]

    try:
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            TextColumn,
            TimeElapsedColumn,
        )

        progress = Progress(
            TextColumn("[bold blue]{task.fields[step]}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("cached:{task.fields[cached]}"),
            TextColumn("failed:{task.fields[failed]}"),
            TimeElapsedColumn(),
            transient=False,
        )
    except ImportError:
        progress = None  # type: ignore[assignment]

    if effective_workers == 1:
        # Single-worker fast path: avoid Pool overhead entirely.
        if progress is not None:
            with progress:
                task = progress.add_task(step_name, total=total, step=step_name, cached=0, failed=0)
                for w in wrapped:
                    sr = _worker_wrapper(w)
                    results.append(sr)
                    done += 1
                    if sr.skipped:
                        cached += 1
                    if not sr.success:
                        failed += 1
                    progress.update(task, advance=1, cached=cached, failed=failed)
        else:
            for w in wrapped:
                sr = _worker_wrapper(w)
                results.append(sr)
                done += 1
        return results

    # Multi-worker path
    pool = Pool(
        processes=effective_workers,
        initializer=initializer,
        initargs=initargs,
    )

    try:
        if progress is not None:
            with progress:
                task = progress.add_task(step_name, total=total, step=step_name, cached=0, failed=0)
                for sr in pool.imap_unordered(_worker_wrapper, wrapped):
                    results.append(sr)
                    done += 1
                    if sr.skipped:
                        cached += 1
                    if not sr.success:
                        failed += 1
                    progress.update(task, advance=1, cached=cached, failed=failed)
        else:
            for sr in pool.imap_unordered(_worker_wrapper, wrapped):
                results.append(sr)
                done += 1
    finally:
        pool.close()
        pool.join()

    return results
