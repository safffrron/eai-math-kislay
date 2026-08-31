from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]


def load_fisher():
    path = ROOT / "scripts/51_capture_fisher_sensitivity.py"
    spec = importlib.util.spec_from_file_location("capture_fisher_vocabulary", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_retained_vocabulary_is_optional(monkeypatch) -> None:
    fisher = load_fisher()
    monkeypatch.setattr(sys, "argv", ["fisher", "--out", "cache.pt"])
    assert fisher.parse_args().vocab_keep_file is None
    monkeypatch.setattr(
        sys, "argv", ["fisher", "--out", "cache.pt", "--vocab-keep-file", "keep.json"]
    )
    assert fisher.parse_args().vocab_keep_file == Path("keep.json")


@pytest.mark.parametrize("values", [[], {}, [1, 1], [-1], [6], [True], [1.0], ["1"]])
def test_keep_ids_must_be_nonempty_unique_integer_and_inbounds(tmp_path, values) -> None:
    fisher = load_fisher()
    path = tmp_path / "keep.json"
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        fisher.load_loss_vocabulary(path, vocab_size=6, device="cpu")


def test_subset_softmax_remaps_labels_and_only_backpropagates_retained_columns(tmp_path) -> None:
    fisher = load_fisher()
    path = tmp_path / "keep.json"
    path.write_text("[4, 1, 3]\n")
    indices, lookup, digest = fisher.load_loss_vocabulary(path, vocab_size=6, device="cpu")
    assert indices.tolist() == [4, 1, 3]
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    labels = torch.tensor([[4, -100, 2, 1]])
    original = labels.clone()
    remapped, skipped = fisher.remap_loss_labels(labels, lookup)
    assert remapped.tolist() == [[0, -100, -100, 1]]
    assert skipped == 1
    assert torch.equal(labels, original)

    logits = torch.tensor(
        [[[50.0, 1.0, 60.0, 2.0, 3.0, 70.0]] * labels.shape[-1]], requires_grad=True
    )
    restricted = logits.index_select(-1, indices)
    loss = F.cross_entropy(restricted.reshape(-1, 3), remapped.reshape(-1))
    expected = F.cross_entropy(torch.tensor([[3.0, 1.0, 2.0]] * 2), torch.tensor([0, 1]))
    assert torch.allclose(loss, expected)
    loss.backward()
    assert torch.count_nonzero(logits.grad[..., [0, 2, 5]]) == 0
    assert torch.count_nonzero(logits.grad[:, [1, 2]]) == 0
    assert torch.count_nonzero(logits.grad[..., [4, 1, 3]]) > 0


def test_all_dropped_targets_remain_ignored(tmp_path) -> None:
    fisher = load_fisher()
    path = tmp_path / "keep.json"
    path.write_text("[1, 3]")
    _, lookup, _ = fisher.load_loss_vocabulary(path, vocab_size=6, device="cpu")
    remapped, skipped = fisher.remap_loss_labels(torch.tensor([[-100, 0, 2, 5]]), lookup)
    assert remapped.eq(-100).all()
    assert skipped == 3
    with pytest.raises(ValueError, match="outside"):
        fisher.remap_loss_labels(torch.tensor([[6]]), lookup)


class TinyFisherModel(torch.nn.Module):
    """CPU-only 100-linear graph satisfying the real capture's architecture audit."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(6, 2)
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {"mlp": torch.nn.ModuleDict({"proj": torch.nn.Linear(2, 2, bias=False)})}
                )
                for _ in range(100)
            ]
        )
        self.head = torch.nn.Linear(2, 6, bias=False)
        self.config = SimpleNamespace(use_cache=True)
        self.seen_inputs = []
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(12).reshape(6, 2) / 10)
            self.head.weight.copy_(torch.arange(12).reshape(6, 2) / 11)
            for layer in self.layers:
                layer["mlp"]["proj"].weight.copy_(torch.eye(2))

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, use_cache=False):
        self.seen_inputs.append(input_ids.detach().clone())
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer["mlp"]["proj"](hidden)
        return SimpleNamespace(logits=self.head(hidden))


class TinyTokenizer:
    eos_token = "EOS"

    def apply_chat_template(self, *_args, **_kwargs):
        return "PROMPT"

    def __call__(self, _text, **kwargs):
        if kwargs.get("return_tensors") == "pt":
            return {"input_ids": torch.tensor([[5, 4, 2, 3, 0]])}
        return {"input_ids": [5, 4]}


@pytest.mark.parametrize("retained", [False, True])
def test_capture_records_vocab_hash_counts_and_preserves_full_input_ids(
    tmp_path, monkeypatch, retained
):
    fisher = load_fisher()
    traces = tmp_path / "traces.jsonl"
    traces.write_text(
        "".join(json.dumps({"problem": str(i), "completion": "answer"}) + "\n" for i in range(8))
    )
    keep = tmp_path / "keep.json"
    keep.write_text("[4, 1, 3]\n")
    out = tmp_path / "fisher.pt"
    model = TinyFisherModel()
    monkeypatch.setattr(fisher, "load_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(fisher, "load_tokenizer", lambda *_args, **_kwargs: TinyTokenizer())
    monkeypatch.setattr(fisher.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        fisher,
        "parse_args",
        lambda: SimpleNamespace(
            model="tiny",
            traces=traces,
            out=out,
            num_samples=8,
            max_length=16,
            seed=34,
            device="cpu",
            cache_dir=None,
            loss_region="completion",
            tail_tokens=128,
            vocab_keep_file=keep if retained else None,
        ),
    )
    fisher.main()
    report = json.loads(out.with_suffix(".pt.json").read_text())
    payload = torch.load(out, weights_only=True)
    assert report["linear_modules"] == 100
    assert report["supervised_tokens_before_vocab"] == 24
    assert report["supervised_tokens"] == (8 if retained else 24)
    assert report["skipped_target_tokens"] == (16 if retained else 0)
    assert report["skipped_all_targets_traces"] == 0
    assert report["vocab_keep_count"] == (3 if retained else None)
    assert report["vocab_keep_file_sha256"] == (
        hashlib.sha256(keep.read_bytes()).hexdigest() if retained else None
    )
    assert payload["skipped_target_tokens"] == report["skipped_target_tokens"]
    assert len(model.seen_inputs) == 8
    assert all(ids.tolist() == [[5, 4, 2, 3, 0]] for ids in model.seen_inputs)
    with torch.no_grad():
        raw_logits = model.head(model.embedding(torch.tensor([[5, 4, 2, 3, 0]])))[:, :-1]
        labels = torch.tensor([[-100, 2, 3, 0]])
        if retained:
            raw_logits = raw_logits[..., [4, 1, 3]]
            labels = torch.tensor([[-100, -100, 2, -100]])
        expected = F.cross_entropy(raw_logits.reshape(-1, raw_logits.shape[-1]), labels.reshape(-1))
    assert report["mean_completion_loss"] == pytest.approx(float(expected))
