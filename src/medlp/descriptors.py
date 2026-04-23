"""Open-source structural descriptors — FreeSASA / BioPython / propka fallback.

Computes the same five structural descriptors originally produced by MOE:
  * BSA_LC_HC  — Buried Surface Area between light chain and heavy chain
  * pro_pI_3D  — Isoelectric point from 3D structure (via propka)
  * dip_hyd_ratio — Hydrophobic dipole ratio (surface hydrophobic moment)
  * patch_ratio   — Charged-to-hydrophobic clustered patch SASA ratio
  * HI            — Hydrophobic imbalance magnitude (Salgado 2006)

When MOE is available, the caller can use ``moe.py`` instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_SURFACE_SASA_THRESHOLD = 5.0
_PATCH_DISTANCE_CUTOFF = 10.0
_MIN_PATCH_RESIDUES = 2

# Eisenberg consensus hydrophobicity scale
_EISENBERG: dict[str, float] = {
    "A": 0.620,
    "R": -2.530,
    "N": -0.780,
    "D": -0.900,
    "C": 0.290,
    "Q": -0.850,
    "E": -0.740,
    "G": 0.480,
    "H": -0.400,
    "I": 1.380,
    "L": 1.060,
    "K": -1.500,
    "M": 0.640,
    "F": 1.190,
    "P": 0.120,
    "S": -0.180,
    "T": -0.050,
    "W": 0.810,
    "Y": 0.260,
    "V": 1.080,
}
_EISENBERG_MIN = min(_EISENBERG.values())
_EISENBERG_MAX = max(_EISENBERG.values())
_EISENBERG_RESCALED: dict[str, float] = {
    aa: (value - _EISENBERG_MIN) / (_EISENBERG_MAX - _EISENBERG_MIN) for aa, value in _EISENBERG.items()
}


@dataclass
class StructuralDescriptors:
    """Container for structural descriptors."""

    BSA_LC_HC: float = np.nan  # Buried Surface Area between LC and HC
    pro_pI_3D: float = np.nan  # Isoelectric point from 3D structure
    pro_dipole_moment: float = np.nan  # Electrostatic dipole moment
    pro_hyd_moment: float = np.nan  # Hydrophobic moment
    pro_patch_hyd: float = np.nan  # Hydrophobic patch area
    dip_hyd_ratio: float = np.nan  # RM = pro_dipole_moment / pro_hyd_moment
    patch_ratio: float = np.nan  # RP = charged patch SASA / hydrophobic patch SASA
    HI: float = np.nan  # Hydrophobic imbalance magnitude (Salgado 2006)

    def to_dict(self) -> dict[str, float]:
        """Serialize descriptor values to the scored-CSV column layout."""
        return {
            "BSA_LC_HC": self.BSA_LC_HC,
            "pro_pI_3D": self.pro_pI_3D,
            "pro_dipole_moment": self.pro_dipole_moment,
            "pro_hyd_moment": self.pro_hyd_moment,
            "pro_patch_hyd": self.pro_patch_hyd,
            "dip_hyd_ratio": self.dip_hyd_ratio,
            "patch_ratio": self.patch_ratio,
            "HI": self.HI,
        }


# ---------------------------------------------------------------------------
# BSA via FreeSASA
# ---------------------------------------------------------------------------


def _compute_bsa(pdb_path: Path) -> float:
    """Compute Buried Surface Area between L and H chains using FreeSASA.

    BSA = 0.5 * (SASA(L) + SASA(H) - SASA(complex))
    """
    try:
        import freesasa  # type: ignore[import-untyped]
    except ImportError:
        logger.warning("freesasa not installed — BSA will be NaN")
        return np.nan

    struct = freesasa.Structure(str(pdb_path))
    result_complex = freesasa.calc(struct)
    sasa_complex = result_complex.totalArea()

    # Discover chains present in the structure
    chains = set()
    for i in range(struct.nAtoms()):
        chains.add(struct.chainLabel(i))

    if len(chains) < 2:
        logger.warning("PDB has fewer than 2 chains — cannot compute BSA")
        return np.nan

    # Compute individual chain SASA by extracting each chain into its own
    # FreeSASA Structure. Interface area is half of the buried area summed
    # over both partners.
    sorted_chains = sorted(chains)
    sasa_individual_sum = 0.0
    for chain_label in sorted_chains[:2]:
        chain_struct = freesasa.Structure()
        for i in range(struct.nAtoms()):
            if struct.chainLabel(i) == chain_label:
                chain_struct.addAtom(
                    struct.atomName(i),
                    struct.residueName(i),
                    struct.residueNumber(i),
                    struct.chainLabel(i),
                    struct.coord(i)[0],
                    struct.coord(i)[1],
                    struct.coord(i)[2],
                )
        res = freesasa.calc(chain_struct)
        sasa_individual_sum += res.totalArea()

    bsa = 0.5 * (sasa_individual_sum - sasa_complex)
    return max(bsa, 0.0)


# ---------------------------------------------------------------------------
# pI via propka (3D structure-based)
# ---------------------------------------------------------------------------


def _compute_pi(pdb_path: Path) -> float:
    """Compute isoelectric point from 3D structure using propka.

    Runs ``propka.run.single()`` on the PDB, writes the ``.pka`` output to
    a temporary directory, and extracts the pI value from the last line.
    Falls back to BioPython sequence-based pI if propka is not installed
    or fails.
    """
    try:
        return _compute_propka_pi(pdb_path)
    except Exception as exc:
        logger.warning("propka pI failed: %s — falling back to sequence-based pI", exc)
        return _compute_sequence_pi(pdb_path)


def _compute_propka_pi(pdb_path: Path) -> float:
    """Run propka on a PDB and parse the pI from the .pka output."""
    import os
    import tempfile

    try:
        import propka.run  # type: ignore[import-untyped]
    except ImportError:
        raise ImportError("propka is not installed")

    # propka writes .pka files to cwd, so we chdir to a temp directory
    saved_cwd = os.getcwd()
    tmpdir = tempfile.mkdtemp(prefix="medlp_propka_")
    try:
        os.chdir(tmpdir)
        # Suppress ALL propka output: redirect OS-level file descriptors so
        # that even C-extension writes and logging StreamHandlers bound to
        # the original sys.stdout/stderr are silenced.
        _devnull = os.open(os.devnull, os.O_WRONLY)
        _saved_fd_out = os.dup(1)
        _saved_fd_err = os.dup(2)
        os.dup2(_devnull, 1)
        os.dup2(_devnull, 2)
        try:
            propka.run.single(str(pdb_path.resolve()))
        finally:
            os.dup2(_saved_fd_out, 1)
            os.dup2(_saved_fd_err, 2)
            os.close(_saved_fd_out)
            os.close(_saved_fd_err)
            os.close(_devnull)
    finally:
        os.chdir(saved_cwd)

    # Find and parse the .pka file
    pka_files = list(Path(tmpdir).glob("*.pka"))
    if not pka_files:
        raise FileNotFoundError(f"propka did not produce a .pka file for {pdb_path.name}")

    pka_path = pka_files[0]
    pi_value = _parse_pka_pi(pka_path)

    # Copy .pka to the same directory as the PDB for reference
    import shutil

    dest = pdb_path.parent / pka_path.name
    shutil.copy2(str(pka_path), str(dest))
    logger.debug("propka .pka file saved to %s", dest)

    # Clean up temp dir
    shutil.rmtree(tmpdir, ignore_errors=True)
    return pi_value


def _parse_pka_pi(pka_path: Path) -> float:
    """Extract the folded pI value from a propka .pka file.

    The last line looks like:
      ``The pI is  9.11 (folded) and  8.89 (unfolded)``
    We return the **folded** pI.
    """
    text = pka_path.read_text()
    for line in reversed(text.splitlines()):
        line_stripped = line.strip()
        if not line_stripped:
            continue
        # Look for the canonical propka pI summary line
        if line_stripped.lower().startswith("the pi is"):
            parts = line_stripped.split()
            # "The pI is  9.11 (folded) and  8.89 (unfolded)"
            #  0   1  2   3      4       5    6       7
            for token in parts[2:]:
                try:
                    return float(token)
                except ValueError:
                    continue

    raise ValueError(f"Could not parse pI from {pka_path}")


def _compute_sequence_pi(pdb_path: Path) -> float:
    """Fallback: compute theoretical pI from the PDB sequence using BioPython."""
    try:
        from Bio.PDB import PDBParser
        from Bio.PDB.Polypeptide import protein_letters_3to1
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
    except ImportError:
        return np.nan

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("ab", str(pdb_path))
    except Exception:
        return np.nan

    full_seq = ""
    for model in structure:
        for chain in model:
            for residue in chain:
                resname = residue.get_resname().strip()
                if resname in protein_letters_3to1:
                    full_seq += protein_letters_3to1[resname]

    if not full_seq:
        return np.nan

    pa = ProteinAnalysis(full_seq)
    return pa.isoelectric_point()


# ---------------------------------------------------------------------------
# Hydrophobic imbalance (Salgado 2006)
# ---------------------------------------------------------------------------


def _compute_hi(pdb_path: Path) -> float:
    """Compute Salgado 2006 hydrophobic imbalance magnitude.

    HI is the magnitude of ``rHI = rH - rC`` where ``rC`` is the
    ASA-weighted surface geometric centre and ``rH`` is the same centre
    corrected by a hydrophobicity scale.
    """
    try:
        import freesasa  # type: ignore[import-untyped]
        from Bio.PDB import PDBParser
        from Bio.PDB.Polypeptide import protein_letters_3to1
    except ImportError:
        return np.nan

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("ab", str(pdb_path))
    except Exception:
        return np.nan

    fs_struct = freesasa.Structure(str(pdb_path))
    result = freesasa.calc(fs_struct)
    residue_sasa = _build_residue_sasa_map(fs_struct, result)

    total_surface_area = 0.0
    total_hydrophobic_weight = 0.0
    weighted_center = np.zeros(3, dtype=float)
    hydrophobic_center = np.zeros(3, dtype=float)

    for model in structure:
        for chain in model:
            for residue in chain:
                resname = residue.get_resname().strip()
                if resname not in protein_letters_3to1:
                    continue
                res_id = _residue_key(chain.id, residue)
                sasa = residue_sasa.get(res_id, 0.0)
                if sasa <= 0.0:
                    continue
                coord = _residue_position(residue, resname)
                if coord is None:
                    continue
                aa = protein_letters_3to1[resname]
                phi = _EISENBERG_RESCALED.get(aa, 0.0)

                total_surface_area += sasa
                weighted_center += sasa * coord
                total_hydrophobic_weight += sasa * phi
                hydrophobic_center += sasa * phi * coord

    if total_surface_area <= 0.0 or total_hydrophobic_weight <= 0.0:
        return np.nan
    r_c = weighted_center / total_surface_area
    r_h = hydrophobic_center / total_hydrophobic_weight
    return float(np.linalg.norm(r_h - r_c))


# ---------------------------------------------------------------------------
# Dipole moment, hydrophobic moment, and hydrophobic patch area
# ---------------------------------------------------------------------------


def _compute_moments_and_patches(pdb_path: Path) -> tuple[float, float, float]:
    """Compute electrostatic dipole moment, hydrophobic moment, and
    hydrophobic patch area from surface residue positions.

    Parameters
    ----------
    pdb_path : Path
        Path to the PDB structure file.

    Returns
    -------
    tuple[float, float, float]
        ``(pro_dipole_moment, pro_hyd_moment, pro_patch_hyd)``:
        dipole moment magnitude, hydrophobic moment magnitude,
        and total SASA across clustered hydrophobic surface patches.
    """
    try:
        import freesasa  # type: ignore[import-untyped]
        from Bio.PDB import PDBParser
        from Bio.PDB.Polypeptide import protein_letters_3to1
    except ImportError:
        return np.nan, np.nan, np.nan

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("ab", str(pdb_path))
    except Exception:
        return np.nan, np.nan, np.nan

    fs_struct = freesasa.Structure(str(pdb_path))
    result = freesasa.calc(fs_struct)

    # Per-residue SASA
    residue_sasa: dict[tuple[str, str], float] = {}
    for i in range(fs_struct.nAtoms()):
        key = (fs_struct.chainLabel(i), fs_struct.residueNumber(i).strip())
        residue_sasa[key] = residue_sasa.get(key, 0.0) + result.atomArea(i)

    # Charge assignments at pH 7.4 (simplified)
    _CHARGE: dict[str, float] = {
        "D": -1.0,
        "E": -1.0,  # negative
        "K": 1.0,
        "R": 1.0,  # positive
        "H": 0.1,  # partially protonated at pH 7.4
    }
    hydrophobic_aa = set("AILMFVWP")

    hyd_moment_vec = np.array([0.0, 0.0, 0.0])
    hyd_total = 0.0
    dipole_vec = np.array([0.0, 0.0, 0.0])
    hyd_patch_area = 0.0

    for model in structure:
        for chain in model:
            for residue in chain:
                resname = residue.get_resname().strip()
                if resname not in protein_letters_3to1:
                    continue
                res_id = (chain.id, str(residue.get_id()[1]))
                sasa = residue_sasa.get(res_id, 0.0)
                if sasa <= _SURFACE_SASA_THRESHOLD:
                    continue  # buried
                aa = protein_letters_3to1[resname]

                ca_coord = None
                if "CA" in residue:
                    ca_coord = np.array(residue["CA"].get_vector().get_array())

                # Hydrophobic moment
                h = _EISENBERG.get(aa, 0.0)
                if h > 0 and ca_coord is not None:
                    hyd_moment_vec += h * ca_coord
                    hyd_total += h

                # Electrostatic dipole moment
                q = _CHARGE.get(aa, 0.0)
                if q != 0.0 and ca_coord is not None:
                    dipole_vec += q * ca_coord

    pro_dipole_moment = float(np.linalg.norm(dipole_vec))
    pro_hyd_moment = float(np.linalg.norm(hyd_moment_vec)) if hyd_total > 0 else 0.0
    hyd_patch_area = float(sum(_cluster_patch_areas(structure, residue_sasa, protein_letters_3to1, hydrophobic_aa)))

    return pro_dipole_moment, pro_hyd_moment, hyd_patch_area


def _compute_patch_ratio(pdb_path: Path) -> float:
    """Compute charged-to-hydrophobic clustered patch SASA ratio.

    Surface residues are clustered geometrically into connected patches using
    CA-atom distance. RP is the ratio of the summed SASA across charged
    patches to the summed SASA across hydrophobic patches.
    """
    try:
        import freesasa  # type: ignore[import-untyped]
        from Bio.PDB import PDBParser
        from Bio.PDB.Polypeptide import protein_letters_3to1
    except ImportError:
        return np.nan

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("ab", str(pdb_path))
    except Exception:
        return np.nan

    fs_struct = freesasa.Structure(str(pdb_path))
    result = freesasa.calc(fs_struct)

    residue_sasa: dict[tuple[str, str], float] = {}
    for i in range(fs_struct.nAtoms()):
        key = (fs_struct.chainLabel(i), fs_struct.residueNumber(i).strip())
        residue_sasa[key] = residue_sasa.get(key, 0.0) + result.atomArea(i)

    hydrophobic_aa = set("AILMFVWP")
    positive_aa = set("KRH")
    negative_aa = set("DE")
    charged_patch_area = float(
        sum(_cluster_patch_areas(structure, residue_sasa, protein_letters_3to1, positive_aa))
    ) + float(sum(_cluster_patch_areas(structure, residue_sasa, protein_letters_3to1, negative_aa)))
    hydrophobic_patch_area = float(
        sum(_cluster_patch_areas(structure, residue_sasa, protein_letters_3to1, hydrophobic_aa))
    )

    if hydrophobic_patch_area <= 0.0:
        return np.nan
    return charged_patch_area / hydrophobic_patch_area


def _cluster_patch_areas(
    structure,
    residue_sasa: dict[tuple[str, str], float],
    protein_letters_3to1,
    residue_types: set[str],
) -> list[float]:
    """Return SASA totals for connected surface patches of a residue class."""
    nodes: list[tuple[np.ndarray, float]] = []

    for model in structure:
        for chain in model:
            for residue in chain:
                resname = residue.get_resname().strip()
                if resname not in protein_letters_3to1:
                    continue
                aa = protein_letters_3to1[resname]
                if aa not in residue_types:
                    continue
                res_id = _residue_key(chain.id, residue)
                sasa = residue_sasa.get(res_id, 0.0)
                if sasa <= _SURFACE_SASA_THRESHOLD or "CA" not in residue:
                    continue
                coord = np.array(residue["CA"].get_vector().get_array(), dtype=float)
                nodes.append((coord, sasa))

    if not nodes:
        return []

    components: list[list[int]] = []
    visited: set[int] = set()
    for idx, _node in enumerate(nodes):
        if idx in visited:
            continue
        stack = [idx]
        component: list[int] = []
        visited.add(idx)
        while stack:
            current = stack.pop()
            component.append(current)
            current_coord = nodes[current][0]
            for other_idx, (other_coord, _other_sasa) in enumerate(nodes):
                if other_idx in visited:
                    continue
                if np.linalg.norm(current_coord - other_coord) <= _PATCH_DISTANCE_CUTOFF:
                    visited.add(other_idx)
                    stack.append(other_idx)
        components.append(component)

    patch_areas = []
    for component in components:
        if len(component) < _MIN_PATCH_RESIDUES:
            continue
        patch_areas.append(float(sum(nodes[index][1] for index in component)))
    return patch_areas


def _build_residue_sasa_map(fs_struct, result) -> dict[tuple[str, str], float]:
    """Aggregate per-atom SASA values into residue-level SASA."""
    residue_sasa: dict[tuple[str, str], float] = {}
    for i in range(fs_struct.nAtoms()):
        key = (fs_struct.chainLabel(i), fs_struct.residueNumber(i).strip())
        residue_sasa[key] = residue_sasa.get(key, 0.0) + result.atomArea(i)
    return residue_sasa


def _residue_key(chain_id: str, residue) -> tuple[str, str]:
    """Build a residue key compatible with FreeSASA residue numbering."""
    hetfield, resseq, icode = residue.get_id()
    if hetfield.strip():
        return (chain_id, f"{resseq}{icode.strip()}")
    insertion = icode.strip()
    return (chain_id, f"{resseq}{insertion}" if insertion else str(resseq))


def _residue_position(residue, resname: str) -> np.ndarray | None:
    """Return the residue position used for Salgado HI.

    Use CB for non-glycine residues and CA for glycine; fall back to CA if CB
    is not available.
    """
    atom_name = "CA" if resname == "GLY" else "CB"
    if atom_name in residue:
        return np.array(residue[atom_name].get_vector().get_array(), dtype=float)
    if "CA" in residue:
        return np.array(residue["CA"].get_vector().get_array(), dtype=float)
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_descriptors(pdb_path: Path) -> StructuralDescriptors:
    """Compute all structural descriptors from a PDB file.

    Falls back to NaN for any descriptor that cannot be computed.
    """
    logger.info("Computing structural descriptors from %s", pdb_path.name)

    bsa = _compute_bsa(pdb_path)
    pi = _compute_pi(pdb_path)
    hi = _compute_hi(pdb_path)
    dipole_moment, hyd_moment, hyd_patch_area = _compute_moments_and_patches(pdb_path)
    dip_ratio = dipole_moment / hyd_moment if hyd_moment and not np.isnan(hyd_moment) and hyd_moment != 0 else np.nan
    patch = _compute_patch_ratio(pdb_path)

    return StructuralDescriptors(
        BSA_LC_HC=bsa,
        pro_pI_3D=pi,
        pro_dipole_moment=dipole_moment,
        pro_hyd_moment=hyd_moment,
        pro_patch_hyd=hyd_patch_area,
        dip_hyd_ratio=dip_ratio,
        patch_ratio=patch,
        HI=hi,
    )
