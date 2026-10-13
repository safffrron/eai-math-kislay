# Mid-semester research pause — 4 October 2026

User requested analysis and cleanup before sharing the latest TA instructions.
**Historical review status:** no new round or submission was authorized by this review. Earlier weekly
repositories/checkpoints remain frozen. This is a working inventory, not a
new experimental checkpoint or submission certification.

**13 October update:** the owner reports midterm evaluation is over. The repo
is being refreshed before new research; no new scores or form receipts supplied.
C's pasted official verification now passes (exit0, size_frac0.366574, sample1/2);
its exact offline container is3,171,971,637B. A/B passes remain owner-reported.
The current [handoff](../HANDOFF.md) and [plan](PLAN.md) supersede historical
waiting-for-instructions actions below. No Round44 is scheduled.

**5 October preparation:** the owner authorized Midsem submission preparation.
[Release operations](../operations/MIDSEM-SUBMISSION.md) supersede the old
waiting-for-instructions action list below. A hidden8/B tile are selected;
the owner reports their upload and official-runtime verification block succeeded.
C now reuses exact Week2 R18 nested-tail in a new offline container, not a new
experiment. C verification was pending at that point; see the update above.

## What we have now

| Target | Provisional priority | Current main | Fresh GSM mean | Why / caveat |
|---|---|---:|---:|---|
| 10% | R41 hidden8, replayed in R43 |230/560 =41.07%|30.00%|Preferred A; +6.625pp family-clustered GSM over CE, +18/128 formal; main alone inconclusive |
| 10% alternate | R40 solution-CE |217/560 =38.75%|23.38%|Stable prior A; better post-hoc diagnostic than hidden8 |
| 20% | R42 tile-weight, replayed in R43 |515/560 =91.96%|84.88%|Best current main; gain mostly MATH500, no established contest/GSM gain |
| 20% alternate | R43 KL exchange |510/560 =91.07%|85.88%|Best B GSM mean, but improvement interval includes zero |
| 20% submitted control | Week5 protect-down |503/560 =89.82%|85.38%|Best diagnostic179; previously official6.4 |
| 40% historical fallback | Week2 R18 nested-tail |Not rerun in R43|Not measured here|Frozen prior submission; no current-policy parity claim |

All R43 A/B packages fit current conservative 864MB/1,728MB ceilings. New TA
documentation can change eligibility/format requirements. Size fit is not
an official smoke pass. Do not translate local accuracy directly to a public
score out of10. In particular, the Week5 A zero was not explained by feedback;
it must not be attributed to a particular failure without evidence.

R43's **new treatments did not establish a general frontier improvement**.
The strongest new finding is transfer support for an older hidden-state A.
Complete tables, paired tests, populations and failure examples are in
[R43 analysis](../../experiments/rounds/r43_accepted_discrete/ANALYSIS.md).
The [candidate shortlist](CANDIDATE-SHORTLIST.md) preserves older panels and
submission flags without mixing their incompatible percentages.

## Preserve these ready-to-restore packages

All below are directories under `checkpoints/r43/packages/`; each contains
the complete research `model.safetensors` container with offline runtime assets.
The current code's `week5_restore.reconstruct` reads this container. Official
submission code/config must still be prepared and tested under the new contract.

| Directory | File bytes | SHA256 |
|---|---:|---|
| `a_hidden` |847,700,737|`53291b40e522f6d4b4dd8f646a310049939cdb30c8ff0025712215c6dcba9105`|
| `a_parent` |847,547,335|`1bed4005b8956c0748ad6f547fd3f5c6ea1258d8a37bd781eefb443951db1475`|
| `b_tile` |1,715,523,380|`84a9987de001bf622585e517764751a310d1f640f5a80587917b132cf8f64482`|
| `b_exchange_kl` |1,716,293,263|`b5a5a91f953a6536f6b19e3958027a000b942d40fd207718413c90c68e7388b0`|
| `b_parent` |1,709,568,252|`eb6bebf7971c18114d90b728a207b78184c1c08396aa53fbba12425d97c13ebb`|

These are research repacks, not automatically the byte-identical prior HF
uploads. Also retain `b_whole`, `b_exchange_ce`, every other packaged endpoint,
the R13/R14/R18 sources, older adapters and all raw experiment evidence.
Do not delete a candidate merely because it loses one stochastic benchmark.

## Pandu cleanup

The reported232GB is total workspace size, not an inventory of removable
files. No exact saving is known until this runs on Pandu. Do not recursively
delete `checkpoints`, a round root, `packages`, `data`, or `experiments`.

```bash
cd ~/projects/eai-math-kislay
git pull
python scripts/218_cleanup_midsemester.py
python scripts/218_cleanup_midsemester.py --apply
du -sh . checkpoints
```

Review the dry run before `--apply`. No eai activation is needed (stdlib only).
This removes only completed R40–43 `restores/` and `learning/`, and R42/R43
raw `.pt` exports whose exact replacement package and source SHA are verified.
It requires completed collection receipts and retained R43 shortlist packages;
refuses active workers/runner locks/symlinks. Every `packages/` directory,
older raw source, adapter, calibration dataset, generation, log and submission
workspace remains. Small training metadata and deletion receipts are saved in
`.work/retention/midsemester-*`.

Deletion is **not sent to trash**. BF16 restores can be decoded again; exact
optimizer-stage resume is lost. A raw `.pt` byte stream/metadata is not
necessarily recreated identically from the container, but the model payload
survives the verified lossless package. Old completed runners should not be
restarted to retrain after cleanup. Their measured models remain usable.
If little is reclaimable, send the dry-run output and `du -sh checkpoints/*
.work/*` for a targeted second pass; do not guess at the remaining232GB.

Local verification:35 targeted review, cleanup, R43 and codec regression tests
pass, including rejection of missing packages, changed hashes and symlinks.
Documentation link audit and Python compilation pass. No Pandu deletion was
performed by this analysis; the user runs the reviewed command there.

## Next, after TA documents arrive

1. Compare new authoritative size denominator, allowed methods, offline API,
   dtypes, evaluator version and submission paths with the existing releases.
2. Choose the strongest eligible model for the actual evaluation distribution;
   do not pretend the 560-question aggregate proves hidden-test dominance.
3. Build a fresh midsemester/week-specific release; verify exact hashes and
   run the required official `eval.sh` on its downloaded offline package.
4. Only then upload/freeze the authorized new submissions and record links.

No research or submission work is scheduled automatically during this pause.

## Pandu storage follow-up

First cleanup completed:17 package-backed raw exports removed,16.16GiB,
receipt `.work/retention/midsemester-e3daix74`. User-reported workspace216G:
checkpoints183G, experiments19G, .work14G, data997M. The previous allow-list
did not include old Week5 restore workspaces, so its modest reduction was expected.

The supplied inventory identifies **43G** at `checkpoints/week05-budget/restores`
and **8.5G** at `checkpoints/week05-staging/restores`. These are expanded copies,
not compressed releases. Official verifier workspaces total14G; removable `.venv`
environments are measured separately so logs/results/receipts survive.

```bash
git pull
python scripts/218_cleanup_midsemester.py --week5-caches
python scripts/218_cleanup_midsemester.py --week5-caches --apply
du -h --max-depth=1 . | sort -h
```

Inspect the preview first. Expect roughly51.5GiB from expanded Week5 copies,
plus whatever the preview identifies as scratch environments (not necessarily
the entire14G). Hash-check original containers, preserve Week2 adapter inputs,
refuse active budget/evaluation workers. Normal Python symlinks inside scratch
venvs are unlinked, never followed; the venv root/ancestors may not be symlinks.
The conda `eai` environment, all submitted files, all candidate packages, and
all results stay intact. Venvs are reproducible with the verifier's pinned uv
setup; verification evidence remains. Hard links/shared caches can make freed
filesystem blocks differ from summed logical bytes. No Pandu deletion has
been performed by the assistant; this follow-up is code/commands only.
