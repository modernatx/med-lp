"""Unit tests for open-source structural descriptor calculations."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest

from medlp.descriptors import _compute_bsa, _compute_hi, _compute_patch_ratio


class _FakeResidue:
    """Minimal Bio.PDB-like residue object for descriptor tests."""

    def __init__(
        self,
        resname: str,
        resseq: int,
        ca_coord: tuple[float, float, float] | None,
        cb_coord: tuple[float, float, float] | None = None,
    ) -> None:
        self._resname = resname
        self._resseq = resseq
        self._atoms = {}
        if ca_coord is not None:
            self._atoms["CA"] = _FakeAtom(ca_coord)
        if cb_coord is not None:
            self._atoms["CB"] = _FakeAtom(cb_coord)

    def get_resname(self) -> str:
        """Return the three-letter residue name."""
        return self._resname

    def get_id(self) -> tuple[str, int, str]:
        """Return a Bio.PDB-style residue identifier tuple."""
        return (" ", self._resseq, " ")

    def __contains__(self, key: str) -> bool:
        """Report whether a named atom is present on the fake residue."""
        return key in self._atoms

    def __getitem__(self, key: str):
        """Return the requested fake atom."""
        return self._atoms[key]


class _FakeVector:
    """Tiny vector wrapper matching the Bio.PDB API used by the code."""

    def __init__(self, coord: tuple[float, float, float]) -> None:
        self._coord = coord

    def get_array(self) -> tuple[float, float, float]:
        """Return the underlying coordinate tuple."""
        return self._coord


class _FakeAtom:
    """Minimal atom object exposing a coordinate vector."""

    def __init__(self, coord: tuple[float, float, float]) -> None:
        self._coord = coord

    def get_vector(self) -> _FakeVector:
        """Return the wrapped coordinate vector."""
        return _FakeVector(self._coord)


class _FakeChain:
    """Iterable container of fake residues."""

    def __init__(self, chain_id: str, residues: list[_FakeResidue]) -> None:
        self.id = chain_id
        self._residues = residues

    def __iter__(self):
        """Iterate over residues in the fake chain."""
        return iter(self._residues)


class _FakeModel:
    """Iterable container of fake chains."""

    def __init__(self, chains: list[_FakeChain]) -> None:
        self._chains = chains

    def __iter__(self):
        """Iterate over chains in the fake model."""
        return iter(self._chains)


class _FakeStructure:
    """Iterable container of fake models."""

    def __init__(self, models: list[_FakeModel]) -> None:
        self._models = models

    def __iter__(self):
        """Iterate over models in the fake structure."""
        return iter(self._models)


class _FakePDBParser:
    """Stub parser that returns a preloaded fake structure."""

    structure: _FakeStructure

    def __init__(self, QUIET: bool = True) -> None:
        self.quiet = QUIET

    def get_structure(self, _name: str, _path: str) -> _FakeStructure:
        """Return the injected fake structure."""
        return self.structure


class _FakeFreeSasaStructure:
    """Stand-in for the subset of the FreeSASA Structure API under test."""

    residues: list[tuple[str, str]]

    def __init__(self, _path: str) -> None:
        self._residues = self.residues

    def nAtoms(self) -> int:
        """Return the number of fake atoms/residue entries."""
        return len(self._residues)

    def chainLabel(self, index: int) -> str:
        """Return the chain label for a fake atom."""
        return self._residues[index][0]

    def residueNumber(self, index: int) -> str:
        """Return the residue number string for a fake atom."""
        return self._residues[index][1]


class _FakeFreeSasaResult:
    """Stand-in for per-atom SASA output from FreeSASA."""

    atom_areas: list[float]

    def __init__(self, _structure: _FakeFreeSasaStructure) -> None:
        self._atom_areas = self.atom_areas

    def atomArea(self, index: int) -> float:
        """Return the SASA assigned to a fake atom."""
        return self._atom_areas[index]


def _install_fake_structure(
    monkeypatch: pytest.MonkeyPatch,
    residues: list[
        tuple[
            str,
            str,
            int,
            float,
            tuple[float, float, float] | None,
            tuple[float, float, float] | None,
        ]
    ],
) -> None:
    """Inject fake FreeSASA and Bio.PDB modules for deterministic tests."""
    fake_chains: dict[str, list[_FakeResidue]] = {}
    freesasa_residues: list[tuple[str, str]] = []
    atom_areas: list[float] = []

    for chain_id, resname, resseq, sasa, ca_coord, cb_coord in residues:
        fake_chains.setdefault(chain_id, []).append(_FakeResidue(resname, resseq, ca_coord, cb_coord))
        freesasa_residues.append((chain_id, str(resseq)))
        atom_areas.append(sasa)

    _FakePDBParser.structure = _FakeStructure(
        [_FakeModel([_FakeChain(cid, chain_res) for cid, chain_res in fake_chains.items()])]
    )
    _FakeFreeSasaStructure.residues = freesasa_residues
    _FakeFreeSasaResult.atom_areas = atom_areas

    fake_freesasa = types.SimpleNamespace(
        Structure=_FakeFreeSasaStructure,
        calc=lambda structure: _FakeFreeSasaResult(structure),
    )

    fake_polypeptide = types.SimpleNamespace(
        protein_letters_3to1={
            "ASP": "D",
            "GLU": "E",
            "GLY": "G",
            "LYS": "K",
            "ARG": "R",
            "HIS": "H",
            "ALA": "A",
            "ILE": "I",
            "LEU": "L",
            "MET": "M",
            "PHE": "F",
            "VAL": "V",
            "TRP": "W",
            "PRO": "P",
            "SER": "S",
        }
    )

    monkeypatch.setitem(sys.modules, "freesasa", fake_freesasa)
    monkeypatch.setitem(sys.modules, "Bio", types.ModuleType("Bio"))
    monkeypatch.setitem(sys.modules, "Bio.PDB", types.SimpleNamespace(PDBParser=_FakePDBParser))
    monkeypatch.setitem(sys.modules, "Bio.PDB.Polypeptide", fake_polypeptide)


def test_hi_uses_salgado_geometric_displacement(monkeypatch: pytest.MonkeyPatch) -> None:
    """HI should equal the Salgado displacement on a simple two-residue system."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "ARG", 1, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ("L", "ILE", 1, 10.0, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
        ],
    )

    hi = _compute_hi(Path("dummy.pdb"))

    assert hi == pytest.approx(5.0)


def test_hi_uses_gly_ca_and_cb_for_other_residues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Glycine should contribute via CA while other residues use CB."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "GLY", 1, 8.0, (1.0, 0.0, 0.0), None),
            ("L", "ARG", 1, 8.0, (50.0, 0.0, 0.0), (5.0, 0.0, 0.0)),
        ],
    )

    hi = _compute_hi(Path("dummy.pdb"))

    assert hi == pytest.approx(2.0)


def test_hi_falls_back_to_ca_when_cb_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """HI should still compute when a non-glycine residue lacks CB."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "ARG", 1, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ("L", "ILE", 1, 10.0, (6.0, 0.0, 0.0), None),
        ],
    )

    hi = _compute_hi(Path("dummy.pdb"))

    assert hi == pytest.approx(3.0)


def test_hi_excludes_zero_asa_residues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Residues with zero accessible surface area should not affect HI."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "ARG", 1, 0.0, (100.0, 0.0, 0.0), (100.0, 0.0, 0.0)),
            ("L", "ARG", 2, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ("L", "ILE", 3, 10.0, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
        ],
    )

    hi = _compute_hi(Path("dummy.pdb"))

    assert hi == pytest.approx(5.0)


def test_hi_returns_nan_when_all_hydrophobic_weights_are_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """HI should be NaN when all residues have zero hydrophobic weight."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "ARG", 1, 10.0, (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            ("L", "ARG", 2, 10.0, (3.0, 0.0, 0.0), (4.0, 0.0, 0.0)),
        ],
    )

    hi = _compute_hi(Path("dummy.pdb"))

    assert math.isnan(hi)


def test_hi_depends_on_spatial_distribution_not_mean_hydrophobicity(monkeypatch: pytest.MonkeyPatch) -> None:
    """HI should change when residue positions change at fixed composition."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "ILE", 1, 10.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            ("H", "ILE", 2, 10.0, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            ("L", "ARG", 1, 10.0, (0.0, 0.0, 0.0), (9.0, 0.0, 0.0)),
            ("L", "ARG", 2, 10.0, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
        ],
    )
    hi_spread = _compute_hi(Path("dummy.pdb"))

    _install_fake_structure(
        monkeypatch,
        [
            ("H", "ILE", 1, 10.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            ("H", "ARG", 1, 10.0, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            ("L", "ILE", 2, 10.0, (0.0, 0.0, 0.0), (9.0, 0.0, 0.0)),
            ("L", "ARG", 2, 10.0, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
        ],
    )
    hi_mixed = _compute_hi(Path("dummy.pdb"))

    assert hi_spread == pytest.approx(4.0)
    assert hi_mixed == pytest.approx(0.5)
    assert hi_spread > hi_mixed


def test_bsa_uses_half_interface_area() -> None:
    """BSA should use the half-interface definition for two-chain complexes."""
    freesasa = pytest.importorskip("freesasa")
    pdb_path = Path(__file__).resolve().parent.parent / "data" / "Trastuzumab_iv.pdb"

    struct = freesasa.Structure(str(pdb_path))
    complex_area = freesasa.calc(struct).totalArea()
    chain_areas = []
    for chain_label in sorted({struct.chainLabel(i) for i in range(struct.nAtoms())}):
        chain_struct = freesasa.Structure()
        for i in range(struct.nAtoms()):
            if struct.chainLabel(i) != chain_label:
                continue
            x, y, z = struct.coord(i)
            chain_struct.addAtom(
                struct.atomName(i),
                struct.residueName(i),
                struct.residueNumber(i),
                struct.chainLabel(i),
                x,
                y,
                z,
            )
        chain_areas.append(freesasa.calc(chain_struct).totalArea())

    expected_bsa = 0.5 * (sum(chain_areas) - complex_area)

    assert _compute_bsa(pdb_path) == pytest.approx(expected_bsa)


def test_patch_ratio_uses_clustered_patch_areas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ratio should sum only connected charged and hydrophobic patches."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "LYS", 1, 12.0, (0.0, 0.0, 0.0), None),
            ("H", "ARG", 2, 18.0, (0.0, 0.0, 8.0), None),
            ("H", "ASP", 3, 100.0, (0.0, 0.0, 30.0), None),
            ("L", "LEU", 1, 10.0, (30.0, 0.0, 0.0), None),
            ("L", "PHE", 2, 30.0, (38.0, 0.0, 0.0), None),
            ("L", "SER", 3, 40.0, (60.0, 0.0, 0.0), None),
        ],
    )

    ratio = _compute_patch_ratio(Path("dummy.pdb"))

    assert ratio == pytest.approx((12.0 + 18.0) / (10.0 + 30.0))
    assert ratio != pytest.approx((12.0 + 18.0 + 100.0) / (10.0 + 30.0))


def test_patch_ratio_returns_nan_without_hydrophobic_surface_area(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ratio should be NaN when no hydrophobic patch is present."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "LYS", 1, 20.0, (0.0, 0.0, 0.0), None),
            ("H", "ARG", 2, 15.0, (0.0, 0.0, 8.0), None),
            ("L", "SER", 1, 25.0, (30.0, 0.0, 0.0), None),
        ],
    )

    ratio = _compute_patch_ratio(Path("dummy.pdb"))

    assert math.isnan(ratio)


def test_patch_ratio_counts_histidine_as_positive_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Histidine should contribute to the positive charged patch numerator."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "HIS", 1, 14.0, (0.0, 0.0, 0.0), None),
            ("H", "LYS", 2, 6.0, (0.0, 0.0, 7.0), None),
            ("L", "LEU", 1, 7.0, (20.0, 0.0, 0.0), None),
            ("L", "PHE", 2, 5.0, (28.0, 0.0, 0.0), None),
            ("L", "VAL", 3, 9.0, (29.0, 0.0, 0.0), None),
        ],
    )

    ratio = _compute_patch_ratio(Path("dummy.pdb"))

    assert ratio == pytest.approx((14.0 + 6.0) / (7.0 + 9.0))


def test_patch_ratio_excludes_non_surface_residues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Buried residues should be ignored by the patch-ratio calculation."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "LYS", 1, 5.0, (0.0, 0.0, 0.0), None),
            ("H", "ARG", 2, 6.0, (0.0, 0.0, 6.0), None),
            ("L", "LEU", 1, 4.0, (20.0, 0.0, 0.0), None),
            ("L", "PHE", 2, 8.0, (20.0, 0.0, 6.0), None),
            ("L", "VAL", 3, 6.0, (20.0, 0.0, 12.0), None),
        ],
    )

    ratio = _compute_patch_ratio(Path("dummy.pdb"))

    assert ratio == pytest.approx(0.0)


def test_patch_ratio_ignores_singleton_charged_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Singleton charged residues should not count as charged patches."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "LYS", 1, 11.0, (0.0, 0.0, 0.0), None),
            ("H", "ASP", 2, 13.0, (30.0, 0.0, 0.0), None),
            ("L", "LEU", 1, 9.0, (60.0, 0.0, 0.0), None),
            ("L", "PHE", 2, 10.0, (68.0, 0.0, 0.0), None),
        ],
    )

    ratio = _compute_patch_ratio(Path("dummy.pdb"))

    assert ratio == pytest.approx(0.0)


def test_patch_ratio_returns_nan_without_hydrophobic_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ratio should be NaN when hydrophobic residues do not form a patch."""
    _install_fake_structure(
        monkeypatch,
        [
            ("H", "LYS", 1, 11.0, (0.0, 0.0, 0.0), None),
            ("H", "ARG", 2, 13.0, (0.0, 0.0, 7.0), None),
            ("L", "LEU", 1, 9.0, (60.0, 0.0, 0.0), None),
            ("L", "PHE", 2, 10.0, (90.0, 0.0, 0.0), None),
        ],
    )

    ratio = _compute_patch_ratio(Path("dummy.pdb"))

    assert math.isnan(ratio)
