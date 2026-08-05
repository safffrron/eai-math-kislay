"""Math evaluation sets and calibration data.

The leaderboard set is hidden and probably postdates the model, so we keep two
tiers deliberately separate:

* **gate**  — small, fast, run on every recipe. Cheap signal for iteration.
* **holdout** — recent competitions we never tune against. The honest estimate.

AIME 2024 is deliberately excluded from the holdout: it is measurably
contaminated (inflating scores 10-20 points over clean contests), so it flatters
every recipe equally and discriminates between none of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


@dataclass
class MathExample:
    example_id: str
    problem: str
    answer: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetSpec:
    """How to pull one benchmark off the Hub.

    Field names differ between mirrors of the same benchmark, so each role lists
    candidate column names tried in order.
    """

    name: str
    hf_id: str
    split: str = "test"
    config: str | None = None
    problem_fields: Sequence[str] = ("problem", "Problem", "question", "Question")
    answer_fields: Sequence[str] = ("answer", "Answer", "solution", "expected_answer")
    tier: str = "gate"
    note: str = ""


REGISTRY: dict[str, DatasetSpec] = {
    "math500": DatasetSpec(
        name="math500",
        hf_id="HuggingFaceH4/MATH-500",
        split="test",
        tier="gate",
        note="500 problems. Fast iteration signal; largely saturated for this model.",
    ),
    "aime25": DatasetSpec(
        name="aime25",
        hf_id="yentinglin/aime_2025",
        split="train",
        tier="holdout",
        note="30 problems. Hard tail — this is where quantization damage shows.",
    ),
    "aime24": DatasetSpec(
        name="aime24",
        hf_id="Maxwell-Jia/AIME_2024",
        split="train",
        tier="contaminated",
        note="Known contaminated. Diagnostic only, never for recipe selection.",
    ),
}


def _resolve_field(row: dict[str, Any], candidates: Iterable[str]) -> str | None:
    lowered = {k.lower(): k for k in row}
    for candidate in candidates:
        key = lowered.get(candidate.lower())
        if key is not None and row[key] is not None:
            return str(row[key])
    return None


def load_dataset_examples(
    spec: DatasetSpec | str,
    limit: int | None = None,
    cache_dir: str | None = None,
) -> list[MathExample]:
    """Load one benchmark into ``MathExample`` records.

    Raises with the observed column names when a field cannot be resolved, so a
    schema change on the Hub produces an actionable error instead of silently
    empty problems.
    """
    from datasets import load_dataset

    if isinstance(spec, str):
        if spec not in REGISTRY:
            raise KeyError(f"Unknown dataset {spec!r}. Known: {sorted(REGISTRY)}")
        spec = REGISTRY[spec]

    kwargs: dict[str, Any] = {"split": spec.split}
    if spec.config:
        kwargs["name"] = spec.config
    if cache_dir:
        kwargs["cache_dir"] = cache_dir

    dataset = load_dataset(spec.hf_id, **kwargs)

    examples: list[MathExample] = []
    for i, row in enumerate(dataset):
        if limit is not None and len(examples) >= limit:
            break
        problem = _resolve_field(row, spec.problem_fields)
        answer = _resolve_field(row, spec.answer_fields)
        if problem is None or answer is None:
            raise ValueError(
                f"{spec.name}: could not resolve problem/answer fields. "
                f"Available columns: {sorted(row)}. "
                f"Tried problem={list(spec.problem_fields)}, answer={list(spec.answer_fields)}."
            )
        examples.append(
            MathExample(
                example_id=f"{spec.name}:{i}",
                problem=problem,
                answer=answer,
                source=spec.name,
                metadata={
                    k: row[k]
                    for k in ("level", "subject", "type", "url", "id")
                    if k in row
                },
            )
        )
    return examples


def load_suite(
    names: Sequence[str],
    limit: int | None = None,
    cache_dir: str | None = None,
) -> list[MathExample]:
    """Load and concatenate several benchmarks. ``limit`` applies per dataset."""
    out: list[MathExample] = []
    for name in names:
        out.extend(load_dataset_examples(name, limit=limit, cache_dir=cache_dir))
    return out


MATH_PROMPT = (
    "Solve the following math problem. Put your final answer inside "
    "\\boxed{{}} on the last line.\n\n"
    "Problem:\n{problem}"
)


def build_prompt(example: MathExample) -> str:
    return MATH_PROMPT.format(problem=example.problem.strip())
