# Script guide

Run commands from the repository root. R52 is the active workflow. Some earlier
scripts are still imported by live runners and release tools; a low script
number does not mean a file is dead.

## Final round and everyday entry points

| Task | Command |
|---|---|
| Search prior work | `python scripts/experiment_lookup.py "method or candidate"` |
| Run/resume R52 after setup and CPU prep | `./scripts/run_round52.sh 2,3` |
| R52 setup on a fresh checkout | `./scripts/setup_round52.sh`; `./scripts/prepare_round52_cpu.sh` |
| Collect R52 evidence | `python scripts/287_collect_round52.py` |
| File-by-file code/data-format audit | `python scripts/repository_inventory.py --json-out .work/repository-inventory.json` |
| Preview safe cache/log cleanup | `python scripts/99_workspace_audit.py` |
| Unit/CPU tests | `python -m pytest -q` |

## Finding the implementation

| Scope | Where to look |
|---|---|
| R52 scripts 282–288 | Prepare, build, train, evaluate, schedule, collect, smoke-test, in that order. [Protocol and CLI examples](../experiments/rounds/r52_final_frontier/ROUND.md). |
| Reused numerical code | [Library map](../src/eaimath/README.md); the active runner imports some earlier round helpers dynamically. |
| Earlier experiments | [Round contracts and evidence](../experiments/rounds/). Search by method or candidate with the lookup above. |
| Release tooling | [Week08](../docs/operations/MIDSEM-SUBMISSION.md) and [Week05](../docs/operations/WEEK05-SUBMISSION-COMPATIBILITY.md). Releases are not modified by routine research. |
| Historical storage tools | [Retention policy](../docs/operations/POST-MIDTERM-RETENTION.md); policies for different rounds are not interchangeable. |

## Retired entry points

38 historical CLIs no longer needed by the remaining code were retired to
[the complete pre-cleanup source tree](https://github.com/safffrron/eai-math-kislay/tree/c4b162a1ac9e2ccae213ddbcfe4a8a8ef917ac96/scripts).
These include the R9–17 launchers, six R38–43 shell launchers, and selected
early setup, build and collection scripts. The scientific record stays in
the round directories. Historical command blocks describe that snapshot.

To read a retired script without switching branches:

```bash
git show c4b162a:scripts/31_build_adaptive_c.py
```

For the entire matching code tree, use a **separate directory**:

```bash
git worktree add --detach ../eai-math-historical-c4b162a c4b162a
```

The historical worktree contains source, not the GPU host's ignored models or data.
