# Script guide

Run commands from the repository root. Numbered scripts and round wrappers keep
their historical paths because runners, exports, tests and resume receipts
refer to them. A completed round is not a recommendation to rerun it.

## Everyday entry points

| Task | Command |
|---|---|
| Search prior work | `python scripts/experiment_lookup.py "method or candidate"` |
| File-by-file code/data-format audit | `python scripts/repository_inventory.py --json-out .work/repository-inventory.json` |
| Preview safe cache/log cleanup | `python scripts/99_workspace_audit.py` |
| Preview completed R51 cleanup before R52 | `python scripts/289_cleanup_completed_r51.py`; optional `--prune-r51` removes lower-ranked exports, then `--apply` |
| Apply the previewed housekeeping | `python scripts/99_workspace_audit.py --apply` |
| Rebuild legacy score/tree views | `python scripts/results.py`; `python scripts/render_tree.py` |
| Preview package-backed checkpoint cleanup | `python scripts/218_cleanup_midsemester.py` |
| Preview lean post-midterm retention | `python scripts/228_cleanup_postmidterm.py --drop-rejected` |
| Preview post-R48 cleanup alongside active R49 | `python scripts/264_cleanup_after48.py --drop-rejected --while-round49`; add `--apply` after reviewing |
| Run/resume the B/C verified-continuation suite | `./scripts/run_round46.sh 2,3 data/traces.jsonl` |
| Collect R46 results and paired failures | `python scripts/239_collect_round46.py` |
| Run/resume correctness RL versus matched solution CE | `./scripts/run_round47.sh 2,3 data/traces.jsonl` |
| Collect R47 paired results, reward/gradient diagnostics and failures | `python scripts/246_collect_round47.py` |
| Prepare/run R48 mega compressor/source suite | `./scripts/setup_round48.sh`; `./scripts/run_round48.sh 2,3 data/traces.jsonl` |
| Inspect implemented R48 scope / collect partial evidence | `./scripts/run_round48.sh --plan`; `python scripts/253_collect_round48.py` |
| Run R49 precision/recovery / collect evidence | `./scripts/setup_round49.sh`; `./scripts/run_round49.sh 2,3 data/traces.jsonl`; `python scripts/262_collect_round49.py` |
| Run R50 stronger-teacher distillation / collect evidence | `./scripts/setup_round50.sh`; `./scripts/run_round50.sh 2,3 data/traces.jsonl`; `python scripts/269_collect_round50.py` |
| Prepare R50 while GPUs are busy | `./scripts/prepare_round50_cpu.sh` (shared BF16 cache ~50 GiB); optional `--skip-restores` |
| Prepare R51 alongside R50 | `./scripts/setup_round51.sh`; `./scripts/prepare_round51_cpu.sh` (optional `--prewarm`, ~17GiB) |
| Run/collect HMMT-led dense A/B learning | `./scripts/run_round51.sh 2,3`; `python scripts/275_collect_round51.py` |
| Prepare final R52 without GPUs | `./scripts/setup_round52.sh`; `./scripts/prepare_round52_cpu.sh` |
| Run/resume final entropy/deletion/output suite | `./scripts/run_round52.sh 2,3`; `python scripts/287_collect_round52.py` |
| Unit/CPU tests | `python -m pytest -q` |

The inventory reads **tracked files only** without importing experiment code or
running training. The workspace audit separately inspects machine-local
clutter. Never use `git clean -fdx`: ignored model/data/evidence paths are valuable.

## Latest research and release tools

| Prefix | Purpose |
|---|---|
| 177–182 | R40 assignment/data frontier |
| 183–192 | Week5 preparation, budget derivatives, upload and official verification |
| 193 | R40 evidence review |
| 194–200 | R41 solution transfer, packaging, evaluation and review |
| 201–209 | R42 constraints, budget allocation, failure/question audit |
| 210–217 | R43 accepted updates, precision exchange, evaluation and review |
| 218 | Guarded midterm checkpoint/scratch cleanup (dry-run by default) |
| 219–222 | Week08 prepare/export/upload/official verification |
| 224–227,229 | R44 data/C baseline, charged recovery, runner, analysis, native smoke |
| 228 | Lean retention: exact deduplication; optional explicit losing-weight deletion |
| 230–234 | R45 source/embedding diagnostics, verified repair, resumable runner, evidence, native smoke |
| 235–240 | R46 verified continuations, matched/early CE, all-contender confirmation, evidence, native smoke |
| 241 | R46 per-worker restore→GPU execution; avoids serial restore barriers |
| 242–248 | R47 TRAIN data/physical reuse, four-attempt rollouts, clipped RLOO/CE, three-wave runner, paired evidence, resumable evaluation, native smoke |
| 249–254 | R48 pinned-source/data preparation, upstream PTQ builder, batch-resumable evaluation, independent workers, evidence, native offline-export smoke |
| 255 | Supplied R47 evidence import into reviewed paths, never server runtime paths |
| 256 | Native Qwen full-Hessian GPU capture shared by R48 QTIP rates |
| 257–263 | R49 frozen data, exact precision splices/native mixed GPTAQ, channel-gain recovery, policy-compatible evaluator, independent runner, diagnostic evidence and native smoke |
| 264 | Post-R48 cache cleanup / opt-in R47–48 losing-weight pruning; stdlib-only, preview-first, preserves R49 inputs |
| 265–270 | R50 frozen hard-data split, pinned9B answer-checked teacher, matched codebook/residual learning, resumable independent runner, paired evidence and native exact-export smoke |
| 271–278 | R51 pinned strong-teacher/HMMT split; dense/LUT/AQLM/PV learning; all32-layer Block-AP; HMMT evaluator, workers, paired evidence, native smoke |
| 282–288 | R52 pinned WaterSIC/Babai/deletion, physical ANS budget, best-BF16 AQLM, output KL, cached resume, matched HMMT confirmation and native smoke |
| 289 | Completed R51 scratch cleanup; opt-in top10/band retention; preserves R52 inputs and all home caches |

**223 was removed:** its abandoned C comparison was disabled after selection
changed to the exact Week2 model. There was no completed experiment to preserve.
The source remains in Git history.

Release tools are publishing/reproduction operations, not housekeeping. Do not
run them against submitted repositories to “refresh” code. Follow
[release operations](../docs/operations/MIDSEM-SUBMISSION.md).

## Historical families (preserved for reproduction)

| Prefix | Scope |
|---|---|
| 00–46 | Shared evaluation/packing, R0–14, Week1 and early migrations |
| 47–72 | R15–23, progress, distillation and Week2 releases |
| 73–93 | R24–26 bounded closure and physical A promotions |
| 94–98 | R27 reset/provenance/replay |
| 99 | Workspace organization audit |
| 100–126 | R28–32 structural, on-policy and reliability experiments |
| 127–131 | R33 preferences/replay; see its underpowered-data audit |
| 132–138 | R34 size/precision contracts, runtime and finalization |
| 139–151 | R35–36 paired-state/grafts and closed-round cleanup |
| 152–160 | R37 prefix recovery/native-Qwen smoke |
| 161–167 | R38 learned representations |
| 168–175 | R39 continuation/repair/audit |
| 176 | Completed R34–38 training/intermediate cleanup |

Each [round directory](../experiments/rounds/) contains its contract and evidence.
`setup_roundNN.sh` and `run_roundNN.sh` belong to that contract; do not upgrade
their dependencies or silently change their policies during cleanup.

## Special cases

- `run_sharded.sh`: physical GPU-list evaluation helper, not tensor parallelism.
- `organize_experiments.py`, `fix_g64_dirs.py`, `rebuild_records.py`:
  historical migrations/repairs; preview and read their scope before applying.
- `render_out_of_box.py`: rebuilds the **tracked** cross-domain research tree;
  review its diff. Main score/tree views are ignored derived files.
- `round29_tile_rans.cpp`: bounded codec experiment, not a shipped CUDA kernel.
- `bench_generate.py`, `plan_configs.py`, `status.py`: legacy diagnostics.

Keep existing paths stable. Future scripts should use explicit imports,
shared tested helpers and ignored round-local runtime output. Do not add another
round without a changed research premise and a matched evaluation plan.
