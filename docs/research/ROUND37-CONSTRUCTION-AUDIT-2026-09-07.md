# Round 37 construction audit — 7 September 2026

Scope: inspect the built Round-37 suite against the recorded R1–R36 search,
retained artifacts, Qwen architecture, failure evidence, and training/evaluation
code. This is an engineering/methodology audit, **not new accuracy evidence**.

## Main judgment

The plateau is real for the explored local/static PTQ neighborhood; it is not
proof of a global limit. R34 reached 475/500 on MATH while its neutral-T1 RIMO
accuracy was 149/335. Termination and hard reasoning still leave substantial
room. R36's easy-set nomination reversed on hard math, so another easy-heavy
selection rule risks repeating that failure even with a better training loss.

Round 37's late-trajectory premise is worth testing, but the first construction
contained a real backward failure and several avoidable confounds. Fix those
before adding still more algorithm names. The implemented revision is described
in [the round protocol](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r37_hart_checkpoint/ROUND.md).

## Reproduced implementation failure

Using an isolated copy of the server's Transformers **5.14.1** and PEFT **0.18.0**,
a tiny real `Qwen3_5ForConditionalGeneration` with three GDN layers and one full
attention layer successfully prefills and computes suffix logits. Backward then
fails: a saved `[2,16,16]` recurrent-state tensor was modified in place.

The pinned cache performs `copy_` updates into existing recurrent/conv storage.
A detached prefix can still be an input saved for the suffix's weight gradient;
`no_grad` on the prefix does not make overwriting that storage safe. The fix
clones cache storage at update boundaries, preserving the tensor needed by
backward, and scopes/restores the patched cache methods per record. Explicit
position IDs make the absolute suffix positions unambiguous. See the official
[Qwen implementation](https://github.com/huggingface/transformers/blob/v5.14.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
and [cache implementation](https://github.com/huggingface/transformers/blob/v5.14.1/src/transformers/cache_utils.py).

This is a demonstrated bug in the **constructed R37 path**. It does not prove
the earlier rounds' negative results were caused by the same bug. In particular,
R35 already detected a full/chunked numerical mismatch and used its documented
fallback. That historical warning was a reason to require parity checks here.

## Methodological corrections

| Finding in revision 1 | Revision-2 action |
|---|---|
| Decoded text was stripped/re-tokenized; stopping tokens could vanish | Persist original vLLM prompt/completion IDs and replay them unchanged |
| Validation records sorted before training could consume the failure budget | Separate 256/64 quotas; prioritize distinct failed IDs; report actual failure power |
| Repeated notation or correct reasoning could become loop negatives | Require dense sustained repeats; correct completed paths are anchors, never negatives |
| Correct-path “trust” was only larger teacher-KL weight | Explicit low-weight observed-token anchor CE, including stopping tokens; no formal trust-region claim |
| Hidden and entropy weights changed together; GDN lacked a matched KD arm | Pure hidden-loss comparison and added GDN-r16 KD control |
| No step-zero candidate forced selection of some update | Keep baseline in validation selection; unchanged results skip duplicate generation |
| Live-adapter loss need not survive BF16 deployment | Measure BF16 stored-factor loss, merged-BF16 loss and surviving changed-weight count |
| Selection emphasized the already saturated MATH-heavy benchmark | Hard-dev100 primary ranking; both n560 policies remain separate safety checks |
| `x_gdn` could not be nominated despite its open status | It is an eligible candidate and always receives hard audits |
| Single-seed hard checks could reward one lucky draw | Two seeds per hard suite, paired flips and question-clustered intervals |
| Previously exposed RIMO described as fresh | Label the 100/235 split as operational development/confirmation, not unseen |
| Changed files could mix with an active server run | Isolated revision2 roots; input and training contracts; no reuse of incompatible outputs |

The HART pair is still a **bundled objective**: confidence, hazard, loop
unlikelihood and anchors are not independently identified. Native GDN readouts
are a compressed state proxy, not full state supervision. Prefix replay is
detached, so these are suffix-gradient experiments rather than full 32k BPTT.
Canonical code-space lookahead, end-to-end recurrence-aware training, genuinely
fresh benchmarks and more diverse verified training failures remain open.

## Verification and remaining limits

- Real tiny Qwen/PEFT, two optimizer steps with nonzero adapters in each of the
  six arms; finite forward/backward and correct-anchor checks.
- FP32 prefix logit relative error approximately `1.18e-7`; BF16 approximately
  `8.32e-4` (0.0832%) on the deterministic tiny smoke. These are numerical
  sanity checks, **not accuracy or 4B parity measurements**.
- Physical-merge smoke checks nonzero learned effects, exact zero-adapter
  identity, and exact BF16 adapter save/reload/merge against the diagnostic.
  The production trainer reports whether updates survive BF16 merge.
- Real orchestration/selector/data/collector code is exercised with simulated
  expensive GPU operations, an injected interruption, resume on different
  physical IDs with the same count, and full evidence finalization.
- All 299 regression tests pass locally. The local system has Torch 2.8;
  the isolated compatibility test changes no existing environment. Pandu setup
  repeats the smoke using its pinned Torch 2.10 and Transformers 5.14.1 stack.
- No full Qwen3.5-4B CUDA run was performed locally. The actual teacher/restored
  R34 prefix audit runs before long rollouts, and actual on-policy paths are
  checked again before caching/training. Incompatible numerics must stop rather
  than generate misleading evidence.

There is no new frontier result yet and no defensible “better than every
published method” claim. A replicated gain here would motivate fresh sealed
confirmation and finer ablations, not automatically establish algorithmic novelty.
