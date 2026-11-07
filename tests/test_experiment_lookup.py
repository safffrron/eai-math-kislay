from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/experiment_lookup.py"
SPEC = importlib.util.spec_from_file_location("experiment_lookup", PATH)
assert SPEC and SPEC.loader
LOOKUP = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LOOKUP
SPEC.loader.exec_module(LOOKUP)


def test_lookup_covers_exact_records_and_decision_trees() -> None:
    entries = LOOKUP.build_entries()
    assert any(row.kind == "record" and "r29_b_width7296" in row.label for row in entries)
    structured = LOOKUP.search_entries(entries, "structured subnet recovery")
    assert any(row.kind == "method" and row.status == "DEAD" for row in structured)
    continuous = LOOKUP.search_entries(entries, "continuous JSD")
    assert any("926/1120" in row.detail for row in continuous)


def test_lookup_keeps_student_visited_research_open_after_round33() -> None:
    entries = LOOKUP.build_entries()
    matches = LOOKUP.search_entries(entries, "student visited long horizon", status="OPEN")
    assert any("behavioral training" in row.label for row in matches)


def test_lookup_archives_round35_and_round36_decisions() -> None:
    entries = LOOKUP.build_entries()
    failed = LOOKUP.search_entries(entries, "paired state residual regression", status="DEAD")
    assert any("21/25" in row.detail for row in failed)
    crossover = LOOKUP.search_entries(entries, "policy matched architecture crossover", status="DEAD")
    assert any("Round 36" in row.label and "p=.01193" in row.detail for row in crossover)
    gdn = LOOKUP.search_entries(entries, "GDN only neutral T1 graft", status="ADOPTED")
    assert any("RIMO" in row.detail for row in gdn)


def test_lookup_preserves_r37_reviewed_gain_and_underpowered_hart():
    entries = LOOKUP.build_entries()
    archive = LOOKUP.search_entries(entries, "x_gdn", kind="archive")
    assert any(row.source.endswith("r37_hart_checkpoint/reviewed-evidence.json") for row in archive)
    hart = LOOKUP.search_entries(entries, "HART v0", status="OPEN")
    assert any("UNDERPOWERED" in row.detail for row in hart)


def test_lookup_covers_reviewed_failures_and_preserved_history():
    entries = LOOKUP.document_entries()
    sources = {row.source for row in entries}
    assert "docs/history/PLAN-THROUGH-MIDSEM.md" in sources
    assert "docs/history/HANDOFF-THROUGH-MIDSEM.md" in sources
    assert "docs/HANDOFF.md" in sources
    assert all(row.status == "HISTORICAL" for row in entries if row.source.startswith("docs/history/"))
    assert "experiments/rounds/r43_accepted_discrete/FAILURE-REVIEW.md" in sources
    assert any(row.source.endswith("r43_accepted_discrete/ANALYSIS.md")
               for row in LOOKUP.search_entries(entries, "hidden8", kind="document"))


def test_proxy_failures_do_not_close_canonical_algorithms():
    entries = LOOKUP.build_entries()
    assert any("Canonical QTIP" in row.label for row in
               LOOKUP.search_entries(entries, "QTIP", kind="method", status="OPEN"))
    assert any("proxy" in row.label for row in
               LOOKUP.search_entries(entries, "parity lattice", kind="method", status="DEAD"))
    assert any("PV-Tuning" in row.label for row in
               LOOKUP.search_entries(entries, "PV Tuning", kind="method", status="OPEN"))
    assert any(row.label == "Full-weight fixed-grid quantization-aware distillation"
               for row in LOOKUP.search_entries(entries, "fixed grid", status="OPEN"))


def test_r48_review_and_r49_build_are_distinct_not_exhaustion_claims():
    entries = LOOKUP.document_entries()
    rows = [row for row in entries if row.source ==
            "experiments/rounds/r48_canonical_frontier/ROUND.md"]
    assert len(rows) == 1
    assert rows[0].status.startswith("COMPLETE — REVIEWED")
    assert any(row.label == 'R48 QTIP full-Hessian native-Qwen port' and row.status == 'ADOPTED'
               for row in LOOKUP.tree_entries())
    assert any(row.label == 'R49 precision reinvestment and fixed-code channel recovery' and row.status == 'ADOPTED'
               for row in LOOKUP.tree_entries())
    assert any(row.source.endswith('r48_canonical_frontier/reviewed-metrics.json')
               for row in LOOKUP.document_entries())
    assert any(row.label == 'R47 numeric correctness RL versus matched canonical CE' and row.status == 'DEAD'
               for row in LOOKUP.tree_entries())


def test_r51_build_is_not_method_exhaustion():
    entries=LOOKUP.tree_entries()
    assert any('R51 upstream AQLM' in r.label and r.status=='BUILT' for r in entries)
    assert any('Canonical additive/vector codebooks plus PV-Tuning' in r.label and r.status=='OPEN' for r in entries)
    assert any('R51 dense contest' in r.label and 'UNMEASURED' in r.detail for r in entries)


def test_r50_review_rejects_recipe_not_distillation_field():
    entries = LOOKUP.tree_entries()
    r50 = next(r for r in entries if r.label == 'R50 stronger-teacher and long-prefix distillation')
    assert r50.status == 'DEAD' and '188lost/0gained' in r50.detail
    assert 'not all distillation' in r50.corpus
    documents = LOOKUP.document_entries()
    assert any(r.source.endswith('r50_stronger_teacher/ANALYSIS.md') for r in documents)
    assert any(r.source.endswith('r50_stronger_teacher/FAILURE-REVIEW.md') for r in documents)
