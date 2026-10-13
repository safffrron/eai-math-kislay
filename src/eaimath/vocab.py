"""Historical vocabulary restriction experiments and storage estimates.

The rationale below describes the early masked-vocabulary protocol. Current
Week08 submissions restore full vocabulary through week5_restore; this module
does not define that release contract. Coverage is not reasoning accuracy.

The tied embedding is 635.7 M params, 15.1% of the model. A math-only model does
not need 248,320 tokens: a 13 k vocabulary retains 98.6% coverage on MATH-500 and
AIME, and math is the easiest domain to trim (far easier than code or
multilingual).

    vocab      params     @4.125 bpw
    248,320    635.7 M    327.8 MB
    32,768      83.9 M     43.3 MB

That 285 MB is 34% of the entire bucket-A ceiling. It is also what makes bucket B
reachable *with a healthy attention stack* -- see `scripts/plan_configs.py`:
without trimming, fitting under 1.68 GB forces full_attn down to ~3 bits, and
full_attn is the most fragile component we have measured (-21 points at 4 bits).

**Two separate jobs, deliberately separated.**

1. `allowed_token_ids` (here) measures the *accuracy cost* of a smaller
   vocabulary with no tokenizer surgery at all: generation is restricted to the
   kept set, so the model produces exactly what a trimmed model could produce.
   This validates the idea before anyone builds the real thing.
2. Actually rebuilding the tokenizer -- filtering merges so the vocabulary stays
   closed, remapping ids, slicing the embedding -- is the shipping step, and it
   only makes sense once (1) says the cost is acceptable.

Doing (1) first also dissolves the zero-logit trap. Zeroing a dropped embedding
row does not remove the token: its logit becomes exactly 0, which wins the argmax
whenever every real logit is negative. Masking at sampling time cannot have that
failure mode.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence

# Every byte-level fallback token, so any string stays encodable, plus the
# specials the chat template depends on. Termination is our failure mode and
# </think> / EOS are the mechanism, so they are never droppable.
ALWAYS_KEEP_TOKENS = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<think>", "</think>",
)


def token_frequencies(texts: Iterable[str], tokenizer) -> Counter:
    """Token id -> count over a corpus, using the model's own tokenizer."""
    counts: Counter = Counter()
    for text in texts:
        counts.update(tokenizer(text, add_special_tokens=False)["input_ids"])
    return counts


def build_keep_set(
    counts: Counter,
    tokenizer,
    target_size: int,
    *,
    priority_counts: Counter | None = None,
    coverage_report: bool = True,
) -> dict[str, Any]:
    """The ``target_size`` most useful token ids, plus everything unconditional.

    Byte-fallback tokens are kept whole rather than by frequency: dropping one
    makes some strings unencodable, and the storage is 256 rows.
    """
    keep: set[int] = set()

    for token in ALWAYS_KEEP_TOKENS:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id >= 0:
            keep.add(token_id)
    for token_id in getattr(tokenizer, "all_special_ids", []) or []:
        keep.add(token_id)

    # Byte-level fallbacks: single-byte pieces the BPE falls back to.
    vocab = tokenizer.get_vocab()
    for token, token_id in vocab.items():
        if len(token) == 1 or (token.startswith("<0x") and token.endswith(">")):
            keep.add(token_id)

    total = sum(counts.values())
    covered = sum(counts[i] for i in keep if i in counts)
    priority_added = 0
    if priority_counts:
        # Round 9 showed that omitted *input* rows are the clearest recoverable
        # loss. Preserve every token seen in disjoint training problems before
        # the much longer completions consume the frequency budget.
        for token_id, _ in priority_counts.most_common():
            if len(keep) >= target_size:
                break
            if token_id not in keep:
                keep.add(token_id)
                covered += counts[token_id]
                priority_added += 1
    for token_id, count in counts.most_common():
        if len(keep) >= target_size:
            break
        if token_id not in keep:
            keep.add(token_id)
            covered += count

    if len(keep) < target_size:
        # The corpus did not contain enough distinct tokens to fill the budget.
        # Silently shipping the short set is what turned the first vocabulary
        # probe into a measurement of "restrict the model to 4k tokens drawn
        # from problem statements" -- which unsurprisingly scored 0.010, and
        # said nothing at all about vocabulary trimming.
        #
        # BPE vocabularies are ordered by merge priority, so low ids are the
        # most generally useful pieces. Filling from the bottom is a defensible
        # completion, and the caller is told it happened.
        filled = 0
        for token_id in range(len(vocab)):
            if len(keep) >= target_size:
                break
            if token_id not in keep:
                keep.add(token_id)
                filled += 1
    else:
        filled = 0

    result: dict[str, Any] = {
        "keep_ids": sorted(keep),
        "kept": len(keep),
        "original_vocab": len(vocab),
        "target_size": target_size,
        "observed_distinct": len(counts),
        "priority_distinct": len(priority_counts or {}),
        "priority_added": priority_added,
        "filled_by_id_order": filled,
    }
    if coverage_report and total:
        result["token_coverage"] = covered / total
        result["dropped_token_mass"] = 1.0 - covered / total
    return result


def embedding_savings(
    original_vocab: int, kept: int, hidden_size: int, bits_per_weight: float
) -> dict[str, float]:
    """Bytes reclaimed by a trim, for the tied embedding + lm_head (counted once)."""
    dropped_params = (original_vocab - kept) * hidden_size
    return {
        "dropped_rows": original_vocab - kept,
        "dropped_params": dropped_params,
        "saved_bytes": dropped_params * bits_per_weight / 8,
        "saved_mb": dropped_params * bits_per_weight / 8 / 1e6,
    }


def sampling_kwargs(keep_ids: Sequence[int] | None) -> dict[str, Any]:
    """SamplingParams kwargs restricting generation to ``keep_ids``.

    Returns empty when there is nothing to restrict, so callers can splat this
    unconditionally.
    """
    if not keep_ids:
        return {}
    return {"allowed_token_ids": list(keep_ids)}
