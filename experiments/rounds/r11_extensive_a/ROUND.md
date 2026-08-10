# Round `r11_extensive_a`

> Validity note added 2026-08-10: the original runner charged 30,000 embedding
> rows and restricted generated output IDs, but its expanded checkpoint still
> contained all 248,320 input rows. Those results are representation screens,
> not yet physical Bucket-A evidence. The corrected builder now zeros omitted
> rows and evaluates against the exact saved keep set; Round 12 uses that path.

- built: 2026-08-10
- target: Bucket A only, conservative physical ceiling 840,000,000 bytes
- hardware: one RTX 6000 Ada for construction; two Ada GPUs for data-parallel evaluation
- evaluation: greedy, repetition penalty 1.20, 32,768-token cap
- training/evaluation data: verified disjoint MATH-training traces for calibration and vocabulary ranking; generation-based held-out gate/checkpoint suites for decisions
- checkpoint policy: retain no expanded Round 11 model; every candidate is reproducible from code, the base checkpoint, and the trace pool

## Question

After Round 10 closed training-free cross-layer MLP sharing, can any genuinely
extreme representation preserve coherent Qwen3.5 math reasoning inside 0.84 GB?

## Outcome — cold-start path closed

All 12 candidates stopped at n=12; none reached n=30. The two calibrated GPTQ
controls scored 0/12. GPTQ MLP@2 parsed 2/12 and full-body@2 parsed 3/12, but
neither produced a correct answer and both truncated 11/12.

All ten nominal Bucket-A representations scored 0/12 with **zero parseable
answers**. The most informative failure was `vq15_uniform`: it finished 11/12
and emitted only 2,733 tokens on average, yet parsed 0/12. Likewise,
`vq1_mlp_protect_gdn` finished 7/12 and parsed 0/12. Therefore termination is
not the primary Bucket-A blocker; the compressed body no longer performs
coherent mathematical reasoning. A learned brevity prior before quantization
cannot address that failure by itself.

Weight reconstruction error was not a sufficient selector. `ternary_uniform`
had the lowest relative error (0.380185) but still parsed 0/12, while the two VQ
allocations above terminated much more often without becoming correct. The GSQ
source audit passed at commit `03fc16484c36`, proving that Qwen3.5 binary and
ternary training can be wired in the current environment; it does not rescue a
training-free cold start.

The original expanded A checkpoints retained uncharged omitted input rows, so
their byte claims are not submission-valid. This can only make the screen more
generous: even with those extra rows every body representation failed. Round 12
uses physically zeroed omitted rows and exact saved output keep sets.

Decision: close training-free scalar, sparse-residual and vector-codebook A
submission paths. Round 12 keeps three physical cold controls, then uses the
available A margin for **charged post-projection MLP LoRA residuals**:

- `ternary_mlp_binary_gdn` + rank-8 BF16 adapter;
- `vq15_uniform` + rank-16 BF16 adapter;
- `vq1_mlp_protect_gdn` + rank-16 BF16 adapter.

The adapter is trained on the already compressed reconstruction, stored
unmerged as part of the representation, charged by its actual on-disk bytes,
and merged only for ordinary BF16 evaluation.

This round is intentionally broad. It separates four questions that a single
long quantization job would confound:

1. Was RTN also responsible for the old **2-bit** failure?
2. Does a scalar ternary or binary grid retain a nonzero reasoning signal?
3. Do a few exact outlier residuals help more than spending another uniform bit?
4. Does vector/additive coding provide a better cold start than scalar grids?

## Research basis and implementation boundary

- [GSQ](https://github.com/IST-DASLab/GSQ) now explicitly lists dense Qwen3.5
  support and optimizes binary/ternary/2-bit grid assignments with
  Gumbel-Softmax after a GPTQ initialization. Its published environment pins
  Torch 2.11 and vLLM 0.20.2, while the verified project environment is Torch
  2.10 and vLLM 0.19.1. Round 11 therefore pins GSQ commit
  `03fc16484c369e3127225615d5e03e8d3a6043e3` and smoke-tests its low-bit
  autograd primitives and hybrid-Qwen wrapper **without installing it or
  changing the current environment**. Full integration is a Round-12 candidate
  only if this round finds a viable cold start.
- [AQLM](https://arxiv.org/abs/2401.06118) motivates residual additive
  codebooks below three bits. The official implementation supports LLaMA,
  Mistral, and Mixtral rather than Qwen3.5 and reports roughly a day to quantize
  a 7B model on one A100. Round 11 implements a bounded weight-only codebook
  screen, not a claim of reproducing AQLM's input-adaptive block optimization.
- [VPTQ](https://arxiv.org/abs/2409.17066) independently motivates vector
  coding below two bits, but its released model support does not establish
  Qwen3.5/Gated-DeltaNet compatibility. It supports the decision to screen
  vector representations; it is not installed into the verified environment.
- [TernaryLLM](https://arxiv.org/abs/2406.07177) shows why ternary PTQ generally
  needs learned scales/shifts and outlier-aware distillation. The untrained
  ternary rows here are floors that size the recovery problem.
- [SLiM](https://arxiv.org/abs/2410.09615) motivates combining quantization,
  structured sparsity, and an error residual instead of treating each in
  isolation. Round 11's exact sparse residual is a simpler storage-audited
  diagnostic of that principle.

All custom representations are expanded to BF16 only for ordinary vLLM
evaluation. Their reports account for actual codes, scales, positions,
codebooks, and 30,000 stored embedding rows. A build aborts before evaluation
if its representation exceeds 840,000,000 bytes.

## Phase 1 — calibrated 2-bit controls

| tag | GPTQ components | purpose | Bucket-A artifact? |
|---|---|---|:--:|
| `control_gptq_mlp2` | MLP at 2 bits; everything else BF16 | retest the Round-1 MLP@2 gibberish result with calibration | no |
| `control_gptq_body2` | MLP + GDN + full attention at 2 bits | test whether the entire body has a coherent 2-bit PTQ cold start | no |

These controls deliberately do not fit A. They answer whether sub-2-bit work
would start from a live model or be asked to resurrect a collapsed one.

## Phase 2 — scalar ternary allocations

Approximate sizes below use the measured component parameter counts. The build
report is authoritative because it accounts tensor by tensor.

| candidate | MLP | GDN | full attention | 30k embedding | approximate MB |
|---|---|---|---|---|--:|
| `ternary_uniform` | ternary g256 | ternary g256 | ternary g256 | INT8 | 829 |
| `ternary_protect_attn` | ternary g256 | ternary g256 | INT2 g128 | INT6 | 826 |
| `ternary_mlp_binary_gdn` | ternary g256 | binary g256 | INT3 g128 | INT8 | 803 |

Ternary storage uses five trits per byte plus BF16 scales. It is not mislabeled
as a convenient 1.58-bit fixed binary container.

## Phase 3 — binary plus exact sparse residuals

| candidate | MLP | GDN | full attention | embedding | approximate MB |
|---|---|---|---|---|--:|
| `sparse2_protect_attn` | binary + 2/128 exact residuals | same | INT3 | INT8 | 799 |
| `sparse4_mlp` | binary + 4/128 residuals | binary + 2/128 | INT2 | INT4 | 825 |

Each exception is charged a BF16 residual value and an in-group position. This
tests whether protecting rare large reconstruction errors is more valuable than
raising every weight uniformly.

## Phase 4 — residual vector codebooks

Every codebook has 16 eight-dimensional BF16 vectors. Each codebook therefore
adds 0.5 index bits per weight; later codebooks encode the residual left by
earlier ones.

| candidate | MLP | GDN | full attention | embedding | approximate MB |
|---|---|---|---|---|--:|
| `vq1_uniform` | 1.0-bit VQ | 1.0-bit VQ | 1.0-bit VQ | INT8 | 523 |
| `vq15_uniform` | 1.5-bit VQ | 1.5-bit VQ | 1.5-bit VQ | INT8 | 746 |
| `vq15_protect_attn` | 1.5-bit VQ | 1.0-bit VQ | INT3 | INT8 | 742 |
| `vq1_mlp_protect_gdn` | 1.0-bit VQ | INT2 | INT3 | INT8 | 744 |
| `vq15_sparse_gdn` | 1.5-bit VQ | binary + 2/128 residuals | INT3 | INT8 | 803 |

The 1-bit row is an aggressive control. The hybrid rows test the component
sensitivity measured in rounds 1–8 instead of assuming uniform precision is
optimal.

## Generation funnel

Every candidate uses the same automatic funnel while its expanded checkpoint
is still on disk:

1. **n=12 screen.** Promote if accuracy is at least 1/12, or if parse is at
   least 0.65 and truncation at most 0.85.
2. **n=30 signal tier.** Promote if accuracy is at least 0.10, or if parse is at
   least 0.75, truncation at most 0.70, and at least one finished answer is
   correct.
3. **n=100 gate.** A true Bucket-A candidate reaching 0.20 accuracy is
   automatically evaluated on all 560 checkpoint problems.

The thresholds prevent eleven collapsed models from each consuming a full
gate, while retaining models that are coherent but initially unlucky on exact
answers. GPTQ controls can reach n=100 but never n=560 because they are not
Bucket-A artifacts.

## Storage, resume, and expected duration

- Only one expanded candidate is present at a time. Peak new checkpoint usage
  should be roughly 10–18 GB rather than 80+ GB.
- Expanded models are deleted after their final tier. Build reports, summaries,
  raw generations, and logs remain; a rerun skips completed candidates.
- Live JSON outputs are gitignored, preventing the untracked-file `git pull`
  collision encountered after Round 8.
- On two RTX 6000 Ada GPUs, expect approximately **20–40 hours**. The lower end
  assumes most extreme candidates stop at n=12; coherent candidates and the
  full-body GPTQ build can extend it beyond one night. Vector-codebook builds
  are intentionally the slowest construction phase.

## Commands

```bash
git pull
./scripts/setup_round11.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round11.sh 2,3 data/traces.jsonl
```

The runner ends by printing one `ROUND 11 EVIDENCE` block. Paste that block;
the individual logs are needed only if its diagnostics section reports a real
failure.
