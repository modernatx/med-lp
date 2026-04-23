"""Configuration and defaults for the medlp pipeline."""

from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from medlp.prefs import load_prefs

# ---------------------------------------------------------------------------
# Default data directory (XDG-compliant)
# ---------------------------------------------------------------------------
_XDG_DATA_HOME = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
DEFAULT_DATA_DIR = _XDG_DATA_HOME / "medlp"

# ---------------------------------------------------------------------------
# Environment variable names for external tools
# ---------------------------------------------------------------------------
ENV_MOE_PATH = "MOE_PATH"
ENV_TANGO_PATH = "TANGO_PATH"
ENV_TANGO_OPTIONS = "TANGO_OPTIONS"
ENV_NETMHCII_PATH = "NETMHCII_PATH"
ENV_IGBLAST_DB = "IGBLAST_DB"

# ---------------------------------------------------------------------------
# Bundled data / SVL resources
# ---------------------------------------------------------------------------
_PACKAGE_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # med-lp/


def _bundled_path(*parts: str) -> Path:
    """Resolve a bundled resource path.

    Prefer resources installed inside the Python package, then fall back to the
    repository layout used during local development.
    """
    package_path = _PACKAGE_ROOT.joinpath(*parts)
    if package_path.exists():
        return package_path
    return _REPO_ROOT.joinpath(*parts)


_REPO_SVL_DIR = _bundled_path("svls")
_DEFAULT_TANGO_OPTIONS = _bundled_path("data", "tango_options.txt")
_DEFAULT_HLA_ALLELES = _bundled_path("data", "hla_ref_set.class_ii.txt")
_MOE_STRUCTURAL_SVL = "structural_descriptors.svl"
_MOE_PDB_DESCRIPTORS_SVL = "descriptors_from_pdb.svl"
_MOE_CDR_SVL = "sequence_annotations.svl"


def _find_executable(name: str) -> Optional[str]:
    """Return the full path to *name* if it is on ``$PATH``, else ``None``."""
    return shutil.which(name)


def _default_max_workers() -> int:
    """Return a conservative automatic worker count based on available CPUs."""
    cpus = os.cpu_count() or 1
    return max(1, cpus // 2)


def _detect_gpu() -> bool:
    """Return ``True`` if CUDA-capable GPU is available (via torch)."""
    try:
        import torch  # type: ignore[import-untyped]

        return torch.cuda.is_available()
    except ImportError:
        return False


@dataclass
class MedLPConfig:
    """Central configuration for a pipeline run."""

    # -- I/O ------------------------------------------------------------------
    input_dir: Path = Path(".")
    output_dir: Path = Path("medlp_output")

    # -- Reference data -------------------------------------------------------
    marketed_scores: Optional[Path] = None
    hla_alleles: Optional[Path] = None
    generate_reference: bool = False

    # -- IgBLAST --------------------------------------------------------------
    igblast_db: Optional[Path] = None
    num_alignments: int = 5
    evalue: float = 1.0
    species: str = "human"

    # -- NetMHCII -------------------------------------------------------------
    netmhcii_method: str = "netmhciipan_el"
    netmhcii_lengths: int = 15
    rank_filter: float = 1.0

    # -- External tool paths --------------------------------------------------
    moe_path: Optional[str] = None
    tango_path: Optional[str] = None
    tango_options: Optional[str] = None
    netmhcii_path: Optional[str] = None

    # -- Behaviour flags ------------------------------------------------------
    skip_tango: bool = False
    skip_netmhcii: bool = False
    skip_moe: bool = False
    skip_moe_descriptors: bool = False
    use_moe_structure: bool = False
    numbering_scheme: str = "chothia"  # ANARCI scheme: chothia, imgt, kabat, martin
    # -- Parallelism & resource control ---------------------------------------
    max_workers: int = 0  # 0 = auto-detect (half of os.cpu_count())
    moe_workers: int = 8  # max concurrent MOE licence slots
    gpu_workers: int = 2  # max concurrent ImmuneBuilder GPU workers
    use_gpu: Optional[bool] = None  # None = auto-detect; True/False = force

    # -- Resume / rerun -------------------------------------------------------
    force_rerun: bool = False  # ignore existing outputs and rerun everything

    # -- PDB-only input mode --------------------------------------------------
    pdb_input: bool = False  # True ⇒ input_dir contains .pdb files only

    # -- Internal / derived ---------------------------------------------------
    data_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR)

    def __post_init__(self) -> None:
        """Resolve tool paths from: CLI → env var → saved prefs → shutil.which."""
        _prefs = load_prefs()

        if self.moe_path is None:
            self.moe_path = os.environ.get(ENV_MOE_PATH) or _prefs.get("moe_path") or _find_executable("moebatch")
        if self.tango_path is None:
            self.tango_path = (
                os.environ.get(ENV_TANGO_PATH) or _prefs.get("tango_path") or _find_executable("agadirwrapper")
            )
        if self.tango_options is None:
            env_opt = os.environ.get(ENV_TANGO_OPTIONS)
            if env_opt and Path(env_opt).is_file():
                self.tango_options = env_opt
            elif _prefs.get("tango_options") and Path(_prefs["tango_options"]).is_file():
                self.tango_options = _prefs["tango_options"]
            elif self.tango_path:
                # Look for Options.txt / Tango_options.txt next to the binary
                tango_dir = Path(self.tango_path).resolve().parent
                for candidate in ("Options.txt", "Tango_options.txt", "tango_options.txt"):
                    p = tango_dir / candidate
                    if p.is_file():
                        self.tango_options = str(p)
                        break
            # Fall back to bundled default
            if self.tango_options is None and _DEFAULT_TANGO_OPTIONS.is_file():
                self.tango_options = str(_DEFAULT_TANGO_OPTIONS)
        if self.netmhcii_path is None:
            self.netmhcii_path = (
                os.environ.get(ENV_NETMHCII_PATH)
                or _prefs.get("netmhcii_path")
                or _find_executable("mhc_II_binding.py")
            )
        if self.igblast_db is None:
            env_db = os.environ.get(ENV_IGBLAST_DB)
            if env_db:
                self.igblast_db = Path(env_db)

        # Ensure paths are Path objects where appropriate
        self.input_dir = Path(self.input_dir)
        self.output_dir = Path(self.output_dir)
        self.data_dir = Path(self.data_dir)
        if self.marketed_scores is not None:
            self.marketed_scores = Path(self.marketed_scores)
        if self.hla_alleles is not None:
            self.hla_alleles = Path(self.hla_alleles)
        if self.igblast_db is not None:
            self.igblast_db = Path(self.igblast_db)

        # Auto-detect parallelism resources
        if self.max_workers <= 0:
            self.max_workers = _default_max_workers()
        if self.use_gpu is None:
            self.use_gpu = _detect_gpu()

    # -- Serialization (for multiprocessing) ----------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict suitable for ``multiprocessing`` transfer."""
        d: dict[str, Any] = {}
        for k, v in asdict(self).items():
            if isinstance(v, Path):
                d[k] = str(v)
            else:
                d[k] = v
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MedLPConfig":
        """Reconstruct from a dict produced by :meth:`to_dict`."""
        path_fields = {
            "input_dir",
            "output_dir",
            "data_dir",
            "marketed_scores",
            "hla_alleles",
            "igblast_db",
        }
        kwargs: dict[str, Any] = {}
        for k, v in d.items():
            if k in path_fields and v is not None:
                kwargs[k] = Path(v)
            else:
                kwargs[k] = v
        return cls(**kwargs)

    # -- Derived directories --------------------------------------------------

    @property
    def validated_dir(self) -> Path:
        return self.output_dir / "validated"

    @property
    def samples_dir(self) -> Path:
        return self.output_dir / "samples"

    @property
    def results_dir(self) -> Path:
        return self.output_dir / "results"

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

    def ensure_dirs(self) -> None:
        """Create all required output directories."""
        for d in (self.validated_dir, self.samples_dir, self.results_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    # -- Tool availability checks --------------------------------------------

    def has_moe(self) -> bool:
        """MOE is usable if the binary exists and skip flag is off."""
        return bool(self.moe_path) and not self.skip_moe

    @property
    def moe_svl_dir(self) -> Optional[Path]:
        """Directory containing MOE SVL protocol files.

        Returns ``None`` when MOE is not available so that SVL files are
        never referenced without a working MOE installation.
        """
        if not self.has_moe():
            return None
        return _REPO_SVL_DIR

    @property
    def moe_structural_svl(self) -> Optional[Path]:
        """Full path to the MOE structural-descriptors SVL (FASTA input).

        Returns ``None`` when MOE is not available.
        """
        if not self.has_moe():
            return None
        p = _REPO_SVL_DIR / _MOE_STRUCTURAL_SVL
        return p if p.is_file() else None

    @property
    def moe_pdb_descriptors_svl(self) -> Optional[Path]:
        """Full path to the MOE PDB-input descriptors SVL.

        Returns ``None`` when MOE is not available.
        """
        if not self.has_moe():
            return None
        p = _REPO_SVL_DIR / _MOE_PDB_DESCRIPTORS_SVL
        return p if p.is_file() else None

    @property
    def moe_cdr_svl(self) -> Optional[Path]:
        """Full path to the MOE CDR-annotation SVL protocol.

        Returns ``None`` when MOE is not available.
        """
        if not self.has_moe():
            return None
        p = _REPO_SVL_DIR / _MOE_CDR_SVL
        return p if p.is_file() else None

    def has_tango(self) -> bool:
        return bool(self.tango_path) and not self.skip_tango

    def has_netmhcii(self) -> bool:
        return bool(self.netmhcii_path) and not self.skip_netmhcii


def default_hla_alleles_path() -> Path:
    """Return the packaged default HLA allele file path."""
    return _DEFAULT_HLA_ALLELES
