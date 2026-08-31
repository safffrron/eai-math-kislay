from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selector_emits_deterministic_nested_top_k_plans() -> None:
    selector = load_script("132_select_mixed_precision_plan.py")
    payload = {
        "second_moments": {
            "model.layers.1.mlp.down_proj": torch.tensor([3.0, 3.0]),
            "model.layers.0.mlp.up_proj": torch.tensor([2.0, 2.0]),
            "model.layers.0.mlp.gate_proj": torch.tensor([2.0, 2.0]),
            "model.layers.0.self_attn.q_proj": torch.tensor([100.0]),
        }
    }
    ranking = selector.rank_mlp_modules(payload, "mean")
    assert [row["module"] for row in ranking] == [
        "model.layers.1.mlp.down_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
    ]
    bundle = selector.build_plan_bundle(
        ranking, upgrade_counts=[3, 1, 2, 2], base_bits=3, upgrade_bits=4
    )
    assert list(bundle["plans"]) == ["top_1", "top_2", "top_3"]
    assert set(bundle["plans"]["top_1"]["selected_modules"]).issubset(
        bundle["plans"]["top_2"]["selected_modules"]
    )
    assert set(bundle["plans"]["top_2"]["selected_modules"]).issubset(
        bundle["plans"]["top_3"]["selected_modules"]
    )
    assert bundle["plans"]["top_1"]["bit_counts"] == {"3": 2, "4": 1}
    assert set(bundle["plans"]["top_1"]["module_bits"].values()) == {3, 4}
    assert set(bundle["plans"]["top_3"]["module_bits"].values()) == {4}


def test_selector_supports_fisher_and_parameter_name_reports() -> None:
    selector = load_script("132_select_mixed_precision_plan.py")
    payload = {
        "second_moments": {
            "model.layers.0.mlp.gate_proj.weight": [2.0, 4.0],
            "model.layers.1.mlp.gate_proj.weight": [1.0, 1.0],
        },
        "output_grad_second_moments": {
            "model.layers.0.mlp.gate_proj.weight": [3.0, 3.0],
            "model.layers.1.mlp.gate_proj.weight": [20.0, 20.0],
        },
    }
    ranking = selector.rank_mlp_modules(payload, "fisher")
    assert ranking[0]["module"] == "model.layers.1.mlp.gate_proj"
    assert ranking[0]["score"] == 20.0
    assert ranking[1]["score"] == 9.0


def test_builder_loads_named_plan_and_anchors_escaped_exact_rules(tmp_path: Path) -> None:
    builder = load_script("10_build_gptq.py")
    module = "model.language_model.layers.0.mlp.gate_proj"
    path = tmp_path / "plans.json"
    path.write_text(
        json.dumps(
            {
                "plans": {
                    "top_1": {"module_bits": {module: 4}},
                    "top_2": {
                        "module_bits": {
                            module: 4,
                            "model.language_model.layers.1.mlp.gate_proj": 4,
                        }
                    },
                }
            }
        )
    )
    plan = builder.load_module_bit_plan(
        path, plan_name="top_1", gptq_components={"mlp"}
    )
    dynamic = builder.build_dynamic_rules(
        bits={"mlp": 3, "linear_attn": 16, "full_attn": 16, "embed": 16},
        gptq_components={"mlp"},
        group_size=128,
        use_gar=True,
        module_bit_plan=plan,
    )
    first_key = next(iter(dynamic))
    assert first_key == r"+:^model\.language_model\.layers\.0\.mlp\.gate_proj$"
    assert dynamic[first_key]["bits"] == 4
    assert plan["selected_plan"] == "top_1"
    assert plan["sha256"]


@pytest.mark.parametrize(
    ("mapping", "components", "message"),
    (
        ({"model.layers.0.mlp.gate_proj": 5}, {"mlp"}, "unsupported GPTQ bit width"),
        (
            {"model.layers.0.mlp.gate_proj.weight": 4},
            {"mlp"},
            "names a parameter",
        ),
        (
            {"model.layers.0.self_attn.q_proj": 4},
            {"mlp"},
            "not listed in --gptq-components",
        ),
    ),
)
def test_builder_rejects_unsafe_or_unsupported_overrides(
    tmp_path: Path, mapping: dict[str, int], components: set[str], message: str
) -> None:
    builder = load_script("10_build_gptq.py")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match=message):
        builder.load_module_bit_plan(path, plan_name=None, gptq_components=components)


def test_loaded_builder_plan_checks_real_module_and_runtime_width() -> None:
    builder = load_script("10_build_gptq.py")
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.gate_proj = torch.nn.Linear(2, 2)
    plan = {"module_bits": {"mlp.gate_proj": 3}}
    quant_config = SimpleNamespace(bits=4, dynamic_get=lambda *_args: 3)
    builder.validate_loaded_module_plan(model, quant_config, plan)
    assert plan["matched_loaded_modules"] == 1
    quant_config.dynamic_get = lambda *_args: 4
    with pytest.raises(ValueError, match="resolves.*to 4 bits"):
        builder.validate_loaded_module_plan(model, quant_config, plan)


def layout_payload(config: str = "m3l4a8e8") -> dict:
    validator = load_script("136_validate_round34_layout.py")
    bits = validator.parse_config(config)
    state = {}
    for layer in range(32):
        for projection in validator.MLP_PROJECTIONS:
            state[f"model.language_model.layers.{layer}.mlp.{projection}.weight"] = {
                "kind": "gptq_codes", "bits": bits["mlp"],
            }
        if layer % 4 != 3:
            for projection in validator.GDN_PROJECTIONS:
                state[f"model.language_model.layers.{layer}.linear_attn.{projection}.weight"] = {
                    "kind": "gptq_codes", "bits": bits["linear_attn"],
                }
    return {
        "format": validator.FORMAT,
        "recipe": config,
        "state_dict": state,
        "report": {"source_gptq_linears": 168},
    }


def test_round34_layout_validates_uniform_and_full_mixed_plan() -> None:
    validator = load_script("136_validate_round34_layout.py")
    payload = layout_payload()
    report = validator.validate_layout(
        payload, config="m3l4a8e8", recipe_bits=validator.parse_config("m3l4a8e8")
    )
    assert report["valid"]
    assert report["actual_counts"] == {"mlp": 96, "linear_attn": 72, "total": 168}
    assert report["bit_counts"] == {"mlp": {"3": 96}, "linear_attn": {"4": 72}}

    payload["recipe"] = "m4l4a8e8"
    names = sorted(name for name in payload["state_dict"] if ".mlp." in name)
    mapping = {name.removesuffix(".weight"): (4 if i < 16 else 3) for i, name in enumerate(names)}
    for name in names:
        payload["state_dict"][name]["bits"] = mapping[name.removesuffix(".weight")]
    report = validator.validate_layout(
        payload,
        config="m4l4a8e8",
        recipe_bits=validator.parse_config("m4l4a8e8"),
        module_bit_plan={"module_bits": mapping},
    )
    assert report["valid"]
    assert report["bit_counts"]["mlp"] == {"3": 80, "4": 16}


def test_round34_layout_catches_ignored_plan_and_incomplete_coverage() -> None:
    validator = load_script("136_validate_round34_layout.py")
    payload = layout_payload("m4l4a8e8")
    names = sorted(name.removesuffix(".weight") for name in payload["state_dict"] if ".mlp." in name)
    mapping = {name: (4 if i < 16 else 3) for i, name in enumerate(names)}
    report = validator.validate_layout(
        payload,
        config="m4l4a8e8",
        recipe_bits=validator.parse_config("m4l4a8e8"),
        module_bit_plan={"module_bits": mapping},
    )
    assert not report["valid"]
    assert len(report["width_mismatches"]) == 80
    del mapping[names[0]]
    report = validator.validate_layout(
        payload,
        config="m4l4a8e8",
        recipe_bits=validator.parse_config("m4l4a8e8"),
        module_bit_plan={"module_bits": mapping},
    )
    assert any("covers 95 MLPs" in error for error in report["errors"])


def test_round34_layout_catches_topology_and_kind_failures() -> None:
    validator = load_script("136_validate_round34_layout.py")
    payload = layout_payload()
    state = payload["state_dict"]
    old = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    wrong = "model.language_model.layers.3.linear_attn.in_proj_qkv.weight"
    state[wrong] = state.pop(old)
    state["model.language_model.layers.0.mlp.gate_proj.weight"]["kind"] = "quant"
    report = validator.validate_layout(
        payload, config="m3l4a8e8", recipe_bits=validator.parse_config("m3l4a8e8")
    )
    assert not report["valid"]
    assert report["actual_counts"]["mlp"] == 95
    assert any("unexpected linear_attn decoder modules" in error for error in report["errors"])


def test_round34_layout_cli_loads_artifact_and_only_writes_valid_marker(
    tmp_path: Path, monkeypatch
) -> None:
    validator = load_script("136_validate_round34_layout.py")
    artifact = tmp_path / "test.pt"
    output = tmp_path / "layout.json"
    payload = layout_payload()
    torch.save(payload, artifact)
    monkeypatch.setattr(validator, "parse_args", lambda: SimpleNamespace(
        artifact=artifact,
        config="m3l4a8e8",
        recipe_bits=validator.parse_config("m3l4a8e8"),
        module_bit_plan=None,
        module_bit_plan_name=None,
        out=output,
    ))
    validator.main()
    assert json.loads(output.read_text())["artifact_sha256"]
    invalid_output = tmp_path / "invalid.json"
    payload["state_dict"].pop(next(iter(payload["state_dict"])))
    torch.save(payload, artifact)
    monkeypatch.setattr(validator, "parse_args", lambda: SimpleNamespace(
        artifact=artifact,
        config="m3l4a8e8",
        recipe_bits=validator.parse_config("m3l4a8e8"),
        module_bit_plan=None,
        module_bit_plan_name=None,
        out=invalid_output,
    ))
    with pytest.raises(SystemExit, match="LAYOUT INVALID"):
        validator.main()
    assert not invalid_output.exists()
