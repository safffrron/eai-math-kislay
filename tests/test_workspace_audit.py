from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/99_workspace_audit.py"
SPEC = spec_from_file_location("workspace_audit", SCRIPT)
assert SPEC and SPEC.loader
MODULE = module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_cache_paths_skip_heavy_artifact_roots(tmp_path: Path) -> None:
    (tmp_path / "src/pkg/__pycache__").mkdir(parents=True)
    (tmp_path / "src/pkg/__pycache__/x.pyc").write_bytes(b"x")
    (tmp_path / "checkpoints/model/__pycache__").mkdir(parents=True)
    (tmp_path / "checkpoints/model/__pycache__/keep.pyc").write_bytes(b"x")

    found = [path.relative_to(tmp_path).as_posix() for path in MODULE.cache_paths(tmp_path)]

    assert found == ["src/pkg/__pycache__"]


def test_broken_markdown_links_are_repo_bounded(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("[docs](docs/README.md)\n")
    (tmp_path / "docs/README.md").write_text(
        "[valid](../README.md) [missing](missing.md) [web](https://example.com)\n"
    )

    assert MODULE.broken_markdown_links(tmp_path) == ["docs/README.md -> missing.md"]
