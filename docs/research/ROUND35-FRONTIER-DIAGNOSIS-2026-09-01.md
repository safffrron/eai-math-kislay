# Why the frontier stalled after Round 35

This review combines the complete repository record with a fresh architecture,
reasoning-quantization and benchmark survey. It distinguishes a saturated
measurement from a saturated model and a failed implementation from a failed
premise.

## Repository-level diagnosis

The project is not stuck because it failed to try enough quantizers. It has
already tested scalar RTN/GPTQ, mixed precision, vocabulary removal, physical
entropy coding, block allocation, Fisher/activation ranking, transforms,
sparsity, vector/scalar sub-2-bit representations, sharing, low-rank recovery,
code QAT, distillation, on-policy adapters, preference objectives, termination
signals, official AutoRound and paired-state residuals. Repeating a rank,
group size, seed or local loss is now local optimization.

The recurring failure is **objective transfer**. Local activation, weight,
JSD, recurrence and held-out regression proxies repeatedly improve, but the
physical autoregressive model does not. Round 35 is the sharpest example:
paired/tail state reconstruction changes more than 3.16B weights yet loses 21
and 25 net checkpoint answers. Research on reasoning quantization similarly
finds that failures concentrate around vulnerable reasoning decisions rather
than average weight error; its proposed measure-locate-restore framing is much
closer to the remaining problem than another global MSE sweep
([Quantization Meets Reasoning](https://arxiv.org/abs/2505.11574)).

Three experimental mismatches compounded that issue:

1. The TA uses thinking mode, temperature 1 and 32k, while recent selection was
   greedy with repetition penalty 1.2. At temperature zero a seed is not an
   independent replicate; at temperature one it is a legitimate policy sample.
2. R35's train population was 97.7% correct, leaving nine failures. Its guard
   could preserve successes but could not learn failure repair. Reasoning-aware
   compression work emphasizes on-policy chain reconstruction, which requires
   informative visited failures rather than mostly teacher-like traces
   ([RAC](https://arxiv.org/abs/2509.12464)).
3. MATH-500 supplies 500/560 development questions and R34 is 475/500. A
   three-answer fluctuation there can select a candidate while AIME/HMMT remains
   only 32/60. This is benchmark-mixture saturation, not capability saturation.

## Qwen3.5 consequence

The official implementation and configuration show 32 text layers, hidden
size 2,560, MLP width 9,216, and full attention every fourth layer. The other
24 layers are recurrent Gated DeltaNet blocks
([configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json),
[implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modular_qwen3_5.py),
[documentation](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/qwen3_5.md)).
GDN's state is a compressed memory updated through erase/write-like gating;
small local changes can compound over a long decode
([Gated DeltaNet-2](https://arxiv.org/abs/2605.22791)). R35 directly observed
enough cached/full-path state divergence to fall back to complete sequences.
Independent linear correction therefore ignores the most architecture-specific
object: the deployed recurrent trajectory.

## Is a new benchmark needed?

Yes, for diagnosis—not to replace the hidden evaluator or to tune indefinitely.
The correct response is a frozen hard audit exposed after candidate selection.
AIME 2026 has 30 integer-answer problems and HMMT February 2026 has 33
exact-answer problems, but both were already used as the Week-2 holdout and
therefore serve only as historical robustness checks
([AIME dataset](https://huggingface.co/datasets/MathArena/aime_2026),
[HMMT dataset](https://huggingface.co/datasets/MathArena/hmmt_feb_2026)). RIMO-N
adds 335 redesigned Olympiad problems with single-integer answers precisely
because older MATH-style suites are saturated and proof grading is unreliable
([RIMO paper](https://arxiv.org/abs/2509.07711),
[dataset](https://huggingface.co/datasets/ziye2chen/RIMO)). Its 335 rows are the
genuinely project-disjoint post-nomination evidence for whether a candidate
repairs hard reasoning or merely moves MATH-500 noise. All remain secondary:
the TA's hidden accuracy is the actual objective.

## Changed-premise sequence

1. **Round 36 now:** zero-overhead quantizer-expert crossover. R34 and
   AutoRound-200 have identical schemas but different per-matrix integer maps.
   Graft exact entries by causal component/depth, or select them using held-out
   activation cost with per-layer/Viterbi coherence. Evaluate first under the
   disclosed temperature-one policy. This can both move the frontier and
   localize the useful AutoRound changes without learning billions of new
   weight deltas.
2. **If GDN/depth grafts win:** optimize native recurrent decode-state drift,
   not all-linear outputs. Use frozen-prefix, detached-cache suffix training
   and correct-base constraints. CKA is a diagnostic/regularizer, not the
   headline selector.
3. **If no graft wins but fresh failures are informative:** construct a large
   disjoint edge pool, sample multiple temperature-one trajectories, and train
   only verified R34-fail/BF16-correct suffixes. Preserve at least 20% unique
   problem IDs for validation and keep correct R34 trajectories as a trust
   region. This is the still-open SimPO/OXA/Recover-LoRA/TrajFusion lane, not a
   rerun of Round 33's one-pair arms.
4. **Storage-only branch:** a faithful transform-lattice/Rice or VQRound/ReRound
   port remains untested. It matters when bytes, rather than behavioral error,
   block a precision allocation; it is not the highest-probability immediate
   accuracy intervention.

This ordering preserves breadth and depth: Round 36 is a cheap architecture
localizer and policy reset; only its evidence decides whether the next expensive
method should target recurrent state or failure-conditioned behavior.
