from medlp.config import _REPO_SVL_DIR, MedLPConfig, _default_max_workers, default_hla_alleles_path


def test_default_hla_alleles_path_exists() -> None:
    assert default_hla_alleles_path().is_file()


def test_svl_files_exist_in_source_tree() -> None:
    """SVL protocol files ship with the repo regardless of MOE availability."""
    assert _REPO_SVL_DIR.is_dir()
    assert (_REPO_SVL_DIR / "structural_descriptors.svl").is_file()
    assert (_REPO_SVL_DIR / "descriptors_from_pdb.svl").is_file()
    assert (_REPO_SVL_DIR / "sequence_annotations.svl").is_file()


def test_svl_properties_none_without_moe() -> None:
    """When MOE is not available, SVL properties must return None."""
    config = MedLPConfig(moe_path=None, skip_moe=True)
    assert config.moe_svl_dir is None
    assert config.moe_structural_svl is None
    assert config.moe_pdb_descriptors_svl is None
    assert config.moe_cdr_svl is None


def test_default_max_workers_uses_half_cpu_count(monkeypatch) -> None:
    monkeypatch.setattr("medlp.config.os.cpu_count", lambda: 8)
    assert _default_max_workers() == 4


def test_default_max_workers_never_drops_below_one(monkeypatch) -> None:
    monkeypatch.setattr("medlp.config.os.cpu_count", lambda: 1)
    assert _default_max_workers() == 1


def test_config_auto_max_workers_uses_default(monkeypatch) -> None:
    monkeypatch.setattr("medlp.config.os.cpu_count", lambda: 8)
    config = MedLPConfig(moe_path=None, skip_moe=True, max_workers=0)
    assert config.max_workers == 4
