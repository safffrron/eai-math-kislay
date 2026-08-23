# Round 25 — known-tree exhaustion and trajectory-trained physical code maps

Round 24 closed seven training-free changed-representation branches. The first
version of Round 25 moved directly to training the integer codes that would
actually be submitted. Before launch, the suite was expanded to resolve every
remaining distinct leaf in both maintained idea trees. This is the boundary
round: known premises receive one frozen kill gate, while the expensive depth
experiment remains direct sequence-level physical-code training.

## Phase 1B — remaining-tree exhaustion

One shared cache captures bounded real Qwen3.5 MLP, full-attention and GDN
matrices and activations, a complete same-shaped MLP depth stack, one SwiGLU
triple, and 4,096 real retained embedding rows. Fourteen independent screens
then cover all still-actionable tree leaves:

| screen | tree premise | frozen gate |
|---|---|---|
| hyperprior | learned neural weight codec | >=10% fewer charged bytes than W4 at no worse activation MSE |
| scale DPCM | predictive log-scale coding | output cosine >=.999 and <=5% NMSE regression |
| butterfly | learned orthogonal Givens transform | >=25% activation-MSE gain over two-bit RTN |
| GDN balance | observability/response-energy head removal | <2% removed energy and <.02 block NMSE |
| KLT | recurrent covariance alignment | >=30% activation-MSE gain at identical bit width |
| sparse residual | succinct gap-coded exceptions | >=15% gain within matched two-bit bytes |
| OPQ | rotated product quantization | >=20% gain within 10% of ordinary-PQ bytes |
| TT embedding | tensor-train tied vocabulary | rank 32/64/128 NMSE <.02 |
| depth Haar | symmetry/depth transform coding | >=90% energy in eight of 32 planes |
| MPO | tensor-network matrix rank | <.05 block NMSE and fewer bytes than BF16 |
| LittleBit | Joint-ITQ latent binary geometry | >=25% gain over matched SVD-sign factors |
| SwiGLU THC | shared interaction factors | complete gate/up/down NMSE <.05 |
| tile dictionary | one cross-component 8x8 dictionary | mean MLP/attention/GDN NMSE <.05 |
| annealed 2-bit | learned discrete low-bit control | >=25% gain over two-bit RTN |

These are explicitly project-native mathematical premise screens, not claims
that a bounded port reproduces every upstream system. A failed frozen gate
closes the mechanism for this project. A pass is not automatically a model:
it must be promoted to its required long-chain, exact-byte, or generation test
inside Round 25 before the tree can be declared exhausted. Supporting codecs
can pass while creating no accuracy candidate.

Three apparent leaves do not warrant new compute. Round-24 aligned predictive
coding already tests the permutation-codec premise and failed its 25% gate.
EOS/final-answer Fisher plus boundary and decoding experiments close the
termination-engram/marker family. Loop-aware calibration is a conditional
requirement for a surviving tied model, and no sharing representation has
survived Rounds 8, 10, or 24. The course's checkpoint-size clarification also
resolves the former on-disk accounting question.

## Phase 3 — direct physical-code depth experiment

All four candidates begin from the exact R13 `m3l4a8e8` GPTQ artifact. A
low-rank proposal field produces bounded ±1 or ±2 code shifts. Rounding and
clamping happen on every forward pass with a straight-through gradient. The
selected integer map is written back into the original packed stream; proposal
parameters and optimizer state are discarded. Thus candidate size is the real
artifact size and there is no adapter or projection gap.

The proposal is initialized with one random factor and one zero factor, making
step zero bit-identical to the physical artifact while retaining an O(1)
code-space gradient scale. Every artifact reports changed-code counts; zero
changes remain a valid no-effect control but cannot be described as recovery.

The four direct-code arms separate scope, rank, mobility and trajectory
weighting:

1. all major GPTQ linears, rank 2, radius 1, uniform positions;
2. attention and GDN linears, rank 4, radius 1, uniform positions;
3. GDN linears, rank 8, radius 1, completion-tail emphasis;
4. all major linears, rank 4, radius 2, completion-tail emphasis.

Every arm uses the same short2500 top-k teacher cache, held-out selection and
physical validation. An n=30 signal prevents a broken artifact from consuming
a gate. All surviving arms receive n=100; the frozen winner receives n=560
alongside the R18 incumbent in the same invocation.

The runner contains 45 resumable stages. Progress is reported every 30 minutes
by default. The final evidence includes every intermediate premise metric,
physical code-change counts, held-out sequence JSD, n=30/n=100 funnels, the
frozen winner, and matched n=560 incumbents. Only after those reports are
resolved may Round 26 be described as entirely new territory.

## Final evidence and interpretation

Round 25 completed 45/45 stages in 18h 08m. The frozen n=100 selector chose
`b_code_gdn_r8_d1_tail` at `.910`, one problem ahead of the nearest direct-code
alternative and tied with the R13 gate control. At
n=560 it scores `.861`, while the same-run R18 grouped-JSD control scores
`.889`. The candidate's conditional correctness is slightly higher
(`.936` vs `.931`), but parse falls `.971→.936`, truncation rises
`.048→.080`, and mean generation rises by 1,123 tokens. The direct changes
therefore damage termination/stability rather than finished-answer quality.

The code statistics explain why the four arms are not a smooth hyperparameter
curve. All-body rank2/radius1 changes only 2,680 codes (`.000082%`), and the
larger all-body radius2 arm changes only 11,819 (`.000361%`). Restricting the
proposal creates 1.44M attention/GDN changes or 1.15M GDN changes. The present
low-rank proposal is gradient-diluted across the full body; increasing radius
does not fix threshold crossing. GDN also obtains the lowest held-out teacher
JSD, but that loss and the n=100 maximum both fail to select the n=560 winner.

Twelve of fourteen bounded tree gates fail. Butterfly and succinct sparse
residuals pass their relative-improvement thresholds at `39.43%` and `61.18%`,
respectively, but retain high absolute NMSE (`.2112/.1177`). They are the only
known-tree leaves entitled to one physical whole-model promotion. They are not
frontier candidates yet.

Verdict: the physical direct-code mechanism is validated, but the tested
low-rank STE parameterization and n=100 selector are rejected as a B
improvement. Exact aggregates and the frozen conclusion are in
`archived-summary.json` and `../../../docs/checkpoints/CHECKPOINT-9.md`.
