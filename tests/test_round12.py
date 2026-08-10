from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from eaimath.peft_compat import (
    QUANT_DISPATCHERS,
    is_runtime_quantized,
    prepare_dense_lora_dispatch,
)


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(accuracy: float, n: int = 560) -> dict:
    return {
        "num_examples": n,
        "accuracy": accuracy,
        "parse_rate": 0.9,
        "truncation_rate": 0.1,
        "mean_generated_tokens": 1000,
        "accuracy_when_finished": accuracy,
    }


def write_summary(root: Path, run: str, accuracy: float, n: int = 560) -> None:
    target = root / run
    target.mkdir(parents=True)
    (target / "summary.json").write_text(json.dumps({"overall": metrics(accuracy, n)}))


def test_round11_selector_preserves_method_diversity_with_partial_evidence(tmp_path) -> None:
    selector = load_script("25_select_round11.py")
    selector.ROUND_DIR = tmp_path
    # Only a non-default scalar row has arrived. Fallbacks should fill sparse
    # and vector rather than spending two of three slots on scalar variants.
    write_summary(
        tmp_path,
        "a_ternary_uniform_signal_n30_t32768_rp120",
        0.3,
        n=30,
    )
    report = selector.select(3)
    families = {selector.FAMILIES[preset] for preset in report["selected"]}
    assert families == {"scalar", "sparse", "vector"}
    assert report["selected"][0] == "ternary_uniform"


def test_round11_selector_switches_to_recovery_portfolio_after_total_collapse(tmp_path) -> None:
    selector = load_script("25_select_round11.py")
    selector.ROUND_DIR = tmp_path
    for preset in selector.FAMILIES:
        write_summary(
            tmp_path,
            f"a_{preset}_screen_n12_t32768_rp120",
            0.0,
            n=12,
        )
        path = tmp_path / f"a_{preset}_screen_n12_t32768_rp120" / "summary.json"
        payload = json.loads(path.read_text())
        payload["overall"]["parse_rate"] = 0.0
        path.write_text(json.dumps(payload))
    report = selector.select(3)
    assert report["cold_start_closed"] is True
    assert tuple(report["selected"]) == selector.RECOVERY_PORTFOLIO


def test_recovery_dataset_masks_completion_tokens_outside_physical_vocab() -> None:
    trainer = load_script("09_brevity_sft.py")

    class Tokenizer:
        eos_token = "<eos>"

        @staticmethod
        def apply_chat_template(*_args, **_kwargs) -> str:
            return "prompt"

        @staticmethod
        def __call__(text: str, **_kwargs) -> dict:
            return {"input_ids": [10, 11] if text == "prompt" else [20, 99, 2]}

    dataset = trainer.TraceDataset(
        [{"problem": "x", "completion": "answer"}],
        Tokenizer(),
        max_length=16,
        allowed_token_ids={2, 10, 11, 20},
    )
    item = dataset[0]
    assert item["input_ids"].tolist() == [10, 11, 20, 99, 2]
    assert item["labels"].tolist() == [trainer.IGNORE, trainer.IGNORE, 20, trainer.IGNORE, 2]


def test_dense_lora_bypasses_only_irrelevant_quantized_dispatchers() -> None:
    class DispatchModule:
        is_bnb_available = staticmethod(lambda: True)
        is_bnb_4bit_available = staticmethod(lambda: True)

    for name in QUANT_DISPATCHERS:
        setattr(
            DispatchModule,
            name,
            staticmethod(
                lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    AssertionError("unpatched quantization dispatcher was called")
                )
            ),
        )

    class Config:
        quantization_config = None

    class Dense:
        config = Config()

    assert is_runtime_quantized(Dense()) is False
    assert prepare_dense_lora_dispatch(Dense(), dispatch_module=DispatchModule) is True
    assert DispatchModule.is_bnb_available() is False
    assert DispatchModule.is_bnb_4bit_available() is False
    for name in QUANT_DISPATCHERS:
        assert getattr(DispatchModule, name)(object()) is None

    class Quantized(Dense):
        is_quantized = True

    original = DispatchModule.dispatch_gptq
    assert prepare_dense_lora_dispatch(Quantized(), dispatch_module=DispatchModule) is False
    assert DispatchModule.dispatch_gptq is original


def test_round12_pruner_keeps_only_same_suite_b_and_c_winners(tmp_path) -> None:
    collector = load_script("26_collect_round12.py")
    collector.ROUND_DIR = tmp_path / "round"
    collector.CHECKPOINTS = tmp_path / "checkpoints"
    collector.ROUND_DIR.mkdir(parents=True)
    collector.CHECKPOINTS.mkdir()

    write_summary(
        collector.ROUND_DIR,
        "short2500_b_m3l3a8e8_v30_checkpoint_t32768_rp120",
        0.80,
    )
    write_summary(
        collector.ROUND_DIR,
        "balanced6000_b_m3l3a8e8_v30_checkpoint_t32768_rp120",
        0.79,
    )
    write_summary(
        collector.ROUND_DIR,
        "short2500_c_m5l6a8e4_checkpoint_t32768_rp120",
        0.91,
    )
    write_summary(
        collector.ROUND_DIR,
        "balanced6000_a_vq15_uniform_recovery_checkpoint_t32768_rp120",
        0.25,
    )

    for branch in collector.BRANCHES:
        for suffix in ("", ".json", ".keep_ids.json"):
            (collector.CHECKPOINTS / f"r12_{branch}_b_v30000.pt{suffix}").write_bytes(b"x")
        (collector.CHECKPOINTS / f"r12_{branch}_c_m5l6a8e4").mkdir()
        (collector.CHECKPOINTS / f"r12_train_{branch}").mkdir()
    winning_adapter = collector.CHECKPOINTS / "r12_balanced6000_a_vq15_uniform_adapter"
    winning_adapter.mkdir()
    winning_a_base = collector.CHECKPOINTS / "r12_balanced6000_a_vq15_uniform"
    winning_a_base.mkdir()
    losing_adapter = collector.CHECKPOINTS / "r12_short2500_a_vq15_uniform_adapter"
    losing_adapter.mkdir()
    unknown = collector.CHECKPOINTS / "do_not_delete"
    unknown.write_bytes(b"user")

    collector.prune()

    assert (collector.CHECKPOINTS / "r12_short2500_b_v30000.pt").is_file()
    assert not (collector.CHECKPOINTS / "r12_balanced6000_b_v30000.pt").exists()
    assert (collector.CHECKPOINTS / "r12_short2500_c_m5l6a8e4").is_dir()
    assert not (collector.CHECKPOINTS / "r12_balanced6000_c_m5l6a8e4").exists()
    assert not (collector.CHECKPOINTS / "r12_train_short2500").exists()
    assert winning_adapter.is_dir()
    assert winning_a_base.is_dir()
    assert not losing_adapter.exists()
    assert unknown.read_bytes() == b"user"


def test_round12_pruner_does_nothing_after_resumable_failure(tmp_path) -> None:
    collector = load_script("26_collect_round12.py")
    collector.ROUND_DIR = tmp_path / "round"
    collector.CHECKPOINTS = tmp_path / "checkpoints"
    collector.ROUND_DIR.mkdir(parents=True)
    collector.CHECKPOINTS.mkdir()
    (collector.ROUND_DIR / "live-short2500-failed.json").write_text("{}")
    trained = collector.CHECKPOINTS / "r12_train_short2500"
    trained.mkdir()

    collector.prune()

    assert trained.is_dir()
