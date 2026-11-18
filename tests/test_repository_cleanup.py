import importlib.util
import json
from pathlib import Path

import pytest

from eaimath.legacy_evidence import deepest_summary, exact_binomial, load as read_report, paired, predictions


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_predictions(root, tag, values):
    path = root / f"{tag}_checkpoint_t32768_rp120/generations.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(dict(example_id=k, correct=v)) for k, v in values.items()))


def test_legacy_pairing_is_unchanged(tmp_path):
    assert predictions(tmp_path, "missing") is None
    assert paired(tmp_path, "missing", tmp_path, "other") is None
    write_predictions(tmp_path, "a", dict(x=True, y=False, z=True))
    write_predictions(tmp_path, "b", dict(x=False, y=True, z=True))
    assert paired(tmp_path, "a", tmp_path, "b") == dict(left_only=1, right_only=1, discordant=2, p=1.)
    write_predictions(tmp_path, "different", dict(x=True))
    assert paired(tmp_path, "a", tmp_path, "different") is None
    assert exact_binomial(0, 0) == 1.
    assert exact_binomial(0, 5) == .0625


def test_collector_uses_deepest_available_tier_without_hiding_invalid_reports(tmp_path):
    tiers = (("gate", "gate label"), ("checkpoint", "checkpoint label"))
    assert deepest_summary(tmp_path, "model", tiers) is None
    for suffix, label in tiers:
        path = tmp_path / f"model_{suffix}_t32768_rp120/summary.json"
        path.parent.mkdir()
        path.write_text('{"overall":{"accuracy":0}}')
        assert deepest_summary(tmp_path, "model", tiers) == (label, {"accuracy": 0}, {})
    path.write_text("broken")
    with pytest.raises(json.JSONDecodeError):
        deepest_summary(tmp_path, "model", tiers)


@pytest.mark.parametrize("name", ["52_collect_round17", "59_collect_round19", "60_collect_round20",
                                 "63_collect_round21", "66_collect_round22"])
def test_old_collectors_keep_importable_api(name):
    collector = load(name)
    assert collector.load is read_report
    assert collector.predictions is predictions
    if not name.startswith("52_"):
        assert collector.exact_binomial is exact_binomial
    if name.startswith(("60_", "63_", "66_")):
        assert collector.paired is paired


def test_inventory_reads_without_executing_code(tmp_path):
    audit = load("repository_inventory")
    (tmp_path / "danger.py").write_text('raise RuntimeError("must not run")\n')
    row = audit.inspect_file(tmp_path, "danger.py")
    assert row["errors"] == [] and row["checks"] == ["Python AST"]
    (tmp_path / "broken.json").write_text('{')
    assert audit.inspect_file(tmp_path, "broken.json")["errors"]
    assert audit.inspect_file(tmp_path, "missing.py")["errors"]
    (tmp_path / "link").symlink_to(tmp_path / "danger.py")
    assert audit.inspect_file(tmp_path, "link")["errors"]


def test_latest_runner_compatibility_exports():
    from eaimath import frontier39, frontier40, frontier41, frontier42, frontier43
    for module in (frontier39, frontier40, frontier41, frontier42, frontier43):
        for name in ("script", "selected_positions", "SOURCE", "sha", "read_rows",
                     "write_rows", "atomic_json", "atomic_torch"):
            assert hasattr(module, name), (module.__name__, name)
