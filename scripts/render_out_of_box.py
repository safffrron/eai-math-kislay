#!/usr/bin/env python3
"""Render the maintained cross-domain compression idea forest.

Each field has its own decision tree. Update status and evidence here, then run:

    python scripts/render_out_of_box.py

The generated document intentionally separates implemented experiments from
promising but gated research and ideas rejected by a concrete project fact.
"""

from __future__ import annotations

from pathlib import Path

OUTPUT = Path("docs/research/out-of-the-box.md")
MARK = {"BUILT": "[+]", "OPEN": "[ ]", "DEAD": "[x]"}


FIELDS: list[dict] = [
    {
        "name": "Information theory and source coding",
        "root": {
            "label": "Spend bytes according to information, not nominal bit width",
            "status": "BUILT",
            "note": "Plain zlib/LZMA and order-0 rANS are measured; only a semantic-context probability model remains open, and every claim still requires a physical exact stream.",
            "children": [
                {
                    "label": "Exact integer-stream entropy audit",
                    "status": "BUILT",
                    "bucket": "B",
                    "note": "Round 12 measured about 101.18 MB of exact zlib savings, over six times its promotion threshold.",
                    "gate": "PASSED; Round 13 physically zlib-codes the whole artifact and charges actual disk bytes.",
                    "children": [
                        {
                            "label": "Streaming zlib physical repack; context-rANS refinement",
                            "status": "BUILT",
                            "bucket": "A/B",
                            "note": "Decode the identical GPTQ, ternary, sparse or VQ symbols; accuracy must be bit-identical.",
                            "gate": "Count streams, tables and decoder; exact code hash is mandatory.",
                        },
                        {
                            "label": "Tile-parallel rANS decoded into GEMM shared memory",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "Round 28's independent-tile audit passes exact decodability while leaving reconstruction unchanged; it is a storage premise, not an accuracy candidate.",
                            "gate": "ROUND 29 PHYSICAL CLOSE: byte-identical 1 MiB order-0 tiles are 1,025,138 bytes larger than zlib. Reopen only with semantic contexts, not a tile-size sweep.",
                        },
                        {
                            "label": "Semantic-context ANS over exact quantized streams",
                            "status": "OPEN",
                            "bucket": "B",
                            "note": "Plain ZIP/zlib and order-0 tile-rANS are measured. The changed premise is a probability model conditioned on tensor role, layer, projection, code bit-plane, group-scale bin and neighboring symbols before ANS coding.",
                            "gate": "CPU-first exact codec bake-off on R34. Charge tables and decoder, verify SHA-256, and require at least 20 MB beyond zlib before any precision reinvestment.",
                        },
                        {
                            "label": "Reinvest entropy savings",
                            "status": "BUILT",
                            "bucket": "A/B",
                            "note": "Upgrade only groups with the largest activation-weighted distortion per added byte.",
                            "gate": "Round13:164.46MB funds W3/W4/W8. R34 expanded-budget W10/W11 now fit but gate87/86 vsR13 90; broad MLP4/vocab24k wins507/560 vs493. Accounting gain is not entropy-codec novelty.",
                        },
                        {
                            "label": "Explicit checkpoint budget reinvestment",
                            "status": "BUILT",
                            "bucket": "B",
                            "note": "Round 34 uses 9,319,828,096 official BF16 weight-file bytes and floor(20%)=1,863,965,619 bytes, adding 181,565,619 over historical B. This is an accounting correction, not a new codec.",
                            "gate": "R34 RETAINED: mlp4_v24k 1,776,135,539B; 507/560 vs493, 34/60 hard vs29. R35 exact replay and confirmation add +8/280 vs R13 with truncation9→3. 87.83MB headroom; exceeds old ceiling93.74MB. Official denominator acceptance remains open.",
                        },
                    ],
                },
                {
                    "label": "Progressive A→B→C correction stream",
                    "status": "BUILT",
                    "bucket": "A/B/C",
                    "note": "JPEG2000-style frozen base plus enhancement passes is physically valid, but the tested answer-tail distortion field does not generalize: Round 19's independent/consensus/EOS/tail-plus rows score .914/.923/.927/.923.",
                    "gate": "MECHANISM FAILED REPLICATION. Keep the Round-18 .946 bitstream as an empirical artifact, but require a new ranking signal before any more C enhancement.",
                },
                {
                    "label": "Grouped Jensen–Shannon post-quantization correction",
                    "status": "BUILT",
                    "bucket": "A/B",
                    "note": "Rounds 18–19 store a charged correction beside the frozen B artifact and match sparse teacher probabilities plus residual mass. Rank8 scores .896 then .891 on the same physical source.",
                    "gate": "ROUND-18 RECIPE RETAINED, LOCAL EXTENSIONS CLOSED. Round20 best=.886; held-out timing, top100/T1, fixed tailboost and structural rank concentration do not beat .896.",
                    "children": [
                        {
                            "label": "Held-out cache/position factorial",
                            "status": "BUILT",
                            "bucket": "B",
                            "note": "Round 20 crosses top64/T2 vs top100/T1 with uniform vs uniform-plus-2x-tail training at rank8 on a fixed 197/32 split. Scores are .886/.864/.868/.873.",
                            "gate": "FAILED as an improvement. Validation selects step24 in three factorial arms but differs from final by <=3.8e-5; top100 and tailboost add no reliable accuracy.",
                        },
                        {
                            "label": "Structural correction-capacity allocation",
                            "status": "BUILT",
                            "bucket": "B",
                            "note": "Rank16 concentrated in MLP-only scores .864; attention/GDN-only scores .880 with trunc=.039 and 7,097 mean tokens.",
                            "gate": "FAILED for frontier accuracy. MLP has the lowest held-out loss but significantly worse generation, invalidating that selector across structures. Attention/GDN remains only a weak directional hint.",
                        },
                        {
                            "label": "Frozen-grid correction projection",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "Round 21 removed the side adapter and snapped its correction into unchanged W3/W4/W8 grids. The best row is .870; even 4x changes zero MLP codes and only 103 GDN codes.",
                            "gate": "FAILED: deterministic nearest rounding erases the low-amplitude learned body update.",
                        },
                        {
                            "label": "Unbiased stochastic sub-grid correction",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "Round 22 samples adjacent integer codes so each expected code equals the continuous learned target, without storing an adapter, residual, scale or zero-point change. Best=.891 without adapter bytes.",
                            "gate": "MECHANISM PROOF, IMPROVEMENT FAILED: matched gain-1 seeds score .871/.891, gain is non-monotonic, and no row beats R18 .896. A realized discrete code map must be trained or validly selected.",
                        },
                    ],
                },
                {
                    "label": "Learned weight hyperprior codec",
                    "status": "DEAD",
                    "bucket": "B/C",
                    "note": "Round 25 trained the charged learned-latent premise on real Qwen weights. Candidate NMSE was .144333 versus .008654 for the W4 baseline: 16.7x the baseline MSE.",
                    "gate": "FAILED: the learned source model destroys far more signal than the conventional scalar representation; close this architecture rather than tune its latent width.",
                },
                {
                    "label": "Zero-overhead dual adaptive codebooks",
                    "status": "DEAD",
                    "bucket": "B/C",
                    "note": "Round 21 learns two scalar codebooks per W4 GDN tensor and stores each group selector in the scale sign. Round 22 makes every arm physically legal with LZMA or family selection.",
                    "gate": "FAILED under local distortion fitting: all five physical rows=.836-.861 and significantly regress versus R18 despite 25-43% lower selected MSE. Local MSE is not a cross-representation objective.",
                },
                {
                    "label": "Error-correcting codes",
                    "status": "DEAD",
                    "note": "They add redundancy against corruption; storage corruption is not the objective.",
                },
            ],
        },
        "sources": [
            ("Asymmetric numeral systems", "https://arxiv.org/abs/1311.2540"),
            ("Successive refinement", "https://isl.stanford.edu/~cover/papers/paper94.pdf"),
            ("EBCOT/JPEG2000", "https://pubmed.ncbi.nlm.nih.gov/18262955/"),
            ("DeepCABAC", "https://arxiv.org/abs/1907.11900"),
            ("Neural Weight Compression", "https://arxiv.org/abs/2510.11234"),
            ("AAAC adaptive codebooks", "https://arxiv.org/abs/2605.08692"),
            ("Tile-rANS weight compression", "https://arxiv.org/abs/2606.15789"),
            ("EntroLLM", "https://arxiv.org/abs/2505.02380"),
        ],
    },
    {
        "name": "Electrical engineering and signal processing",
        "root": {
            "label": "Treat quantization as a rate–distortion problem",
            "status": "BUILT",
            "note": "Historical transform leaves have measured gates. Round 34 reopens precision placement only under a newly explicit physical checkpoint budget.",
            "children": [
                {
                    "label": "Per-group rate–distortion water-filling",
                    "status": "BUILT",
                    "bucket": "A/B/C",
                    "note": "Measure activation-weighted distortion for binary/ternary/2/3/4/6/8-bit choices and solve the exact byte knapsack.",
                    "gate": "Round 14 row-block 64 passed at C=.929; block16=.925 and block4=.921 show sensitivity noise below the useful scale.",
                    "children": [
                        {
                            "label": "Per-tensor activation-weighted allocator",
                            "status": "BUILT",
                            "bucket": "C",
                            "note": "Round 13 short-source activation allocation scored .923 vs .914 for matched weight MSE under 3.35 GB.",
                            "gate": "PASSED; the interaction failed on original Qwen but earned block-level refinement on short2500.",
                        },
                        {
                            "label": "Answer-tail Fisher successive refinement",
                            "status": "BUILT",
                            "bucket": "C",
                            "note": "Round 18 reaches .946, but Round 19's independent tail, geometric consensus and EOS rankings reach only .914/.923/.927; exact-map tail-plus is .923.",
                            "gate": "FAILED REPLICATION. Do not reuse answer-tail Fisher as a general allocator; retain the anomalous Round-18 artifact only as best observed evidence.",
                        },
                        {
                            "label": "Nested module-moment W3/W4 allocation",
                            "status": "BUILT",
                            "bucket": "B",
                            "note": "Round34 activation top64=501/560,Fisher top64=500,top72=493;R13=493,uniformMLP4/vocab24k=507. All packed layouts match. top72 lowers loops but increases finished-wrong to50.",
                            "gate": "EXACT MAPS NOT WINNERS; Fisher not validated as superior. ScaleBITS-inspired moments are not its full bidirectional algorithm. Next causal depth is fixedMLP4/vocab24k-or30k/embedW4-orW8 under measured bytes, not another same-map top-k sweep.",
                        },
                        {
                            "label": "Log-scale DPCM",
                            "status": "DEAD",
                            "bucket": "A",
                            "note": "Round 25's physical six-bit scale reconstruction improved MSE by only .185% and produced output cosine .975975.",
                            "gate": "FAILED: it misses the frozen .999 cosine gate and supplies no meaningful quality-rate lever.",
                        },
                        {
                            "label": "Learned orthogonal butterfly transform",
                            "status": "DEAD",
                            "bucket": "A/B",
                            "note": "Round 25's learned-Givens screen lowers matched two-bit activation MSE by 39.43%, clearing its relative gate. Absolute NMSE remains .211191 and output cosine .890126.",
                            "gate": "FAILED Round 26: both legal 812.909 MB artifacts score 0/12, zero parse and full truncation despite a 42.85% held-out bridge gain.",
                        },
                    ],
                },
                {
                    "label": "Block-floating scale normalization",
                    "status": "DEAD",
                    "bucket": "C",
                    "note": "Round 16 moved tiny group scales into FP16's normal range at unchanged tensor bytes, but scored .923 versus raw physical .932.",
                    "gate": "FAILED: raw-only=16, normalized-only=11 (p=.442), and measured maximum scale error was identical.",
                },
                {
                    "label": "Tokenizer-string predictive embedding fill",
                    "status": "BUILT",
                    "bucket": "B",
                    "note": "The 701,760-byte dictionary enabled the Round-13 physical W3/W4/W8 frontier at .879.",
                    "gate": "PASSED and retained. Round 14 closed further exact input-row expansion as a primary accuracy lever.",
                },
                {
                    "label": "Activation-ordered first-order sigma–delta",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Noise-shape binary/ternary error after ordering coordinates by calibration activation structure; storage is unchanged.",
                    "gate": "FAILED Round 13 n=12: zero accuracy/parse; weight error also worsened to .640079.",
                },
                {
                    "label": "Walsh–Hadamard coefficient codec",
                    "status": "DEAD",
                    "bucket": "A/C",
                    "note": "Round 12 measured C=.887 and every A row at zero accuracy/parse; fixed transforms are closed.",
                    "gate": "FAILED on generation despite matched storage.",
                },
                {
                    "label": "Generic DCT/wavelets on unaligned dense weights",
                    "status": "DEAD",
                    "note": "Weight coordinates have no demonstrated spatial smoothness; only symmetry-aligned depth transforms reopen this premise.",
                },
            ],
        },
        "sources": [
            ("Transform quantization", "https://arxiv.org/abs/2009.01174"),
            ("Rate–distortion bit allocation", "https://arxiv.org/abs/2506.05664"),
            ("Sigma–delta noise shaping", "https://arxiv.org/abs/2106.02614"),
            ("Graph-signal recovery", "https://arxiv.org/abs/1503.05432"),
            ("ButterflyQuant", "https://arxiv.org/abs/2509.09679"),
            ("ScaleBITS mixed-precision allocation", "https://arxiv.org/abs/2602.17698"),
        ],
    },
    {
        "name": "Control theory and dynamical systems",
        "root": {
            "label": "Compress Qwen3.5's recurrent GDN as a dynamical system",
            "status": "BUILT",
            "note": "Rounds 25–26 close every represented recurrent/local-code premise; none earns long-chain promotion, so future work must introduce a new global behavioral object.",
            "children": [
                {
                    "label": "Empirical balanced GDN head reduction",
                    "status": "DEAD",
                    "bucket": "A/B",
                    "note": "Round 25 measured block NMSE .045136 after admissible coupled-head reduction.",
                    "gate": "FAILED the frozen .02 coherence limit; do not promote to long-chain generation.",
                },
                {
                    "label": "Hybrid-group representation learning plus global codebook correction (R38)",
                    "status": "BUILT",
                    "bucket": "A",
                    "note": "Full latent weights and centroids learn across3GDN+1attention on student-prefix inputs; matched direct/progressive schedules and whole-model KL. Final physical ternary body at resolved932MB ceiling. This is not a stability theorem or an official EfficientQAT reproduction.",
                    "gate": "R38 MEASURED: direct900.751MB gives13/100 gate and29/300 fresh audit,84% truncation; progressive final0/24. Local1/24 vs global2/24 cannot establish causality. Preserve weak A lead; next change short-prefix training horizon rather than another NMSE-only sweep.",
                },
                {
                    "label": "Failure-state repair as a controlled intervention (R38)",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "Same BF16 teacher and hard problem population, different reached prefix; >=128 matched verified failures, anchors<=half failures, equal supervised tokens. No privileged answer enters prompts.",
                    "gate": "R38 UNDERPOWERED/UNTRAINED:204 failures yield36 matched pairs;20 would train after validation. Only one teacher attempt per cut0/128/512. Audit cut-level yield and expand distinct correct repairs; do not call this an accuracy rejection of repair learning.",
                },
                {
                    "label": "Long-horizon correction with physically charged state capacity (R39)",
                    "status": "BUILT",
                    "bucket": "A/B",
                    "note": "A matched short/long global KL, complete-answer CE and joint rank16GDN residual inside A bytes; B exact later-prefix intervention with common complete anchors. Motivated by observed constraint drift, not a proven stability mechanism.",
                    "gate": "R39 MEASURED: longKD A67/68 vs parent50/47 out of300 on same numeric audit, provisional gain, not isolated horizon causality. CE has stronger exposed-dev trade-off; charged GDN factors add18.48MB without improvement over CE. B full +6/+8 audit but -5/-4 main policies; repair untrained at20 matched pairs. Full training16 hard+512 anchors exposes acquisition constraints. Frozen scores; no novel-algorithm claim from known ingredients.",
                },
                {
                    "label": "Global discrete control with rotating latent-weight updates (R40)",
                    "status": "OPEN",
                    "bucket": "A/B",
                    "note": "A rotates one native layer's latent weights through whole-model KD, all centroids globally trained; compare fresh data, repeat control and final-hidden-state KD. B removes full/repair intersection and balances hard/anchor strata. No extra inference controller or uncharged state.",
                    "gate": "R40 MEASURED: rotating-QAT gate20/dev13, no audit; only~0.012% MLP/GDN code changes per-matrix mean, so broad discrete-learning hypothesis remains open. Fresh-data CE/hidden A38.83%/35.33% vs parent22.17% on matched new DeepMath; provisional recipe gain, not isolated hidden/data causality or novelty. B27/28 hard IDs remains underpowered; balanced audit72% vs x_gdn76.67%. Next change useful data/trajectory fidelity, not another cold proxy. Raw A/B packages need current TA-size audit.",
                },
                {
                    "label": "Reasoning-token relational geometry (R41)",
                    "status": "BUILT",
                    "bucket": "A",
                    "note": "Learn codebooks while matching off-diagonal token cosine-Gram structure from BF16 teacher, on top of full-vocab KL and complete-solution CE. Same data/parent/steps as CE and hidden-state controls. RKD-inspired variant, not a new-algorithm claim or explicit logical constraint enforcement.",
                    "gate": "R41 MEASURED LIMITED:847.70MB fits; dev34% ties CE16 and loses lexical nomination, so no main/audit rejection. Common validation improves22.4%, yet all four A final objectives nearly coincide. Relation term~0.00071 vs~0.419 base loss at final block; gradient strength unmeasured. No novelty/frontier claim; a stronger changed treatment would be needed, not identical repetition.",
                },
                {
                    "label": "Verified constraint contrasts with discrete code adaptation (R42)",
                    "status": "OPEN",
                    "bucket": "A",
                    "note": "Formal-methods/control-inspired proposal: independently generate symbolically checked valid and single-violation reasoning steps, balance superficial cues, and learn margins while packed code assignments can change. Not R41 Gram geometry and not a claimed novel algorithm.",
                    "gate": "R42 COMPLETE: fixed+constraint222/560 ties parent but audit36.13 vs41.21%, formal67 vs73/128; gap objective improves without reliable transfer. Both movable arms1/560 despite800M+ actual code changes per cumulative visits; validation diverges before export. Reject exact long constant-LR schedule, not bounded discrete learning or all constraint supervision. Early collapse gates needed: movable arms used37.2% of output tokens. Fresh DeepMath has yes/no numeric-label mismatches; frozen scores unchanged. No new algorithm/frontier claim.",
                },
                {
                    "label": "Deployed-prefix feedback with charged residual control (R44)",
                    "status": "BUILT",
                    "bucket": "A/B/C",
                    "note": "Control/distribution-shift viewpoint: reference vs static vs refreshed student prefixes, JSD vs full reverse KL, frozen parent plus stored BF16 low-rank corrections. Same questions and optimizer continuation; not new OPD or sampled OnlineQAT replication.",
                    "gate": "R44 MEASURED: A offline-JSD252/560 vs220, GSM282/800 vs234. B offline GSM+32 but main-8 and more truncation; C nominees no broad gain. Parent B517/C525 vs teacher528main. Keep A gain, change B/C information premise; past8k untrained, no verified correction or novelty claim.",
                },
                {
                    "label": "Privileged verified witness as corrective feedback (R45)",
                    "status": "BUILT",
                    "bucket": "B/C",
                    "note": "Learning/control transfer: answer-verified source witness conditions only teacher, not deployed student. Contrast full-reference CE with witness-JSD on actual wrong prefixes, same parents/questions/anchors. Preserve correct student alternatives and full<=16k causal history. SSOPD/RG-OPD motivated, not their RL estimators or claimed invention.",
                    "gate": "R45 MEASURED:226B/179C failures, four nonzero charged training arms. B CE ties dev144/176 with fewer tokens; C witness ties150/176, both missed full confirmation by tie-break. C CE validation best256 then drift. B scale50 main-5/GSM+13, C uniform6 main+3/GSM+12, not robust dominance. Embedding swap fails. Witness next-token targets were not verified actual repairs; R46 changes that premise.",
                },
                {
                    "label": "Outcome-verified continuation with matched replay control (R46)",
                    "status": "BUILT",
                    "bucket": "B/C",
                    "note": "Learning/control transfer: resume real failed student prefixes using blind vs witness-conditioned teachers; verify generated continuation answers before imitation. Learn only new tokens, paired with canonical solutions to the same accepted questions and correct-student anchors. No test-time witness, verifier, ensemble or multi-turn inference. RISE/SCoRe motivated, not replication of their algorithms or a proof-correctness claim.",
                    "gate": "R46 MEASURED: B repair504/560,336/400,69/126 vs matched506,336,76; parent508,342,68. C pairs skipped53<64train; C early fixes truncation not correctness. Witness/short6 retained as alternatives. Independent inspection finds bad gold and nonunique construction labels. Exact recipe not promoted; no proof-correctness or method-exhaustion claim.",
                },
                {
                    "label": "Outcome feedback on frozen compressed policy with paired imitation (R47)",
                    "status": "DEAD",
                    "bucket": "B/C",
                    "note": "Control/learning transfer: actual four-attempt correctness advantages, trust anchored to original compressed policy, three physically exported refreshes. Same mixed-outcome questions for CE controls; cleaner exact-numeric official TRAIN labels and uniform completion sites. No teacher-witness inference context, length reward, new quantizer or claimed algorithm invention.",
                    "gate": "MEASURED: B RL500main/326GSM/230fresh vs508/342/239; C508/350/239 vs525/372/248. CE worse, all12 packages physically fit. Only310B/125C mixed groups from18432rollouts; premise/quantity omissions and arithmetic regressions. Reject these exact recipes, not all outcome RL/full-parameter learning. Fresh256 now exposed; no frontier.",
                },
                {
                    "label": "Larger-teacher long-horizon transfer with sparse labels (R50)",
                    "status": "DEAD",
                    "bucket": "A/B/C",
                    "note": "Knowledge transfer: verified9B solutions versus matched canonical targets,8k/30k prefixes, charged residual/centroid adaptation. All16 exports fit; real29949-token prefixes, at most98304 direct labels. This is sequence distillation, not a novel quantizer.",
                    "gate": "R50 MEASURED: B8k main199/fresh54 vs511/242,188 paired losses/0 gains; A77/26 vs243/87; C177/52 vs527/241. Teacher34/63 vs adapted4B43/63. Reject this narrow sparse ending-biased recipe, not stronger-teacher or long-context learning as a field. Reopen with full-size parity/early generation evidence, harder verified targets, dense labels and retained parent capability. R51 tests changed premises; unmeasured, no automatic promotion.",
                },
                {
                    "label": "Capability-preserving dense transfer after destructive imitation (R51)",
                    "status": "BUILT",
                    "bucket": "A/B",
                    "note": "Matched dense30k versus dense30k plus full-vocabulary KL to the original compressed parent at64 uniform completion sites. Same hard R1/QwQ data, capacity, LR and prefix curriculum. Share frozen base with a stateless reference pass; no inference teacher. Known regularization, not claimed algorithm invention.",
                    "gate": "UNMEASURED: bounded native initialization probe and full HMMT63 at32updates before128/384. Stop only severe correct-count loss by predeclared futility rule; retain early package and label later steps unrun. HMMT alone nominates, separate hard transfer confirms. AQLM/PV/block/LUT alternatives remain; no guaranteed frontier or restriction to tiny local tuning.",
                },
                {
                    "label": "Transactional accepted code edits and precision exchange (R43)",
                    "status": "BUILT",
                    "bucket": "A/B",
                    "note": "Control/optimization transfer: propose small native-gradient integer-code edits or actual MLP3/4 exchanges, measure end-to-end loss, backtrack/reject before committing. A targets all/MLP/GDN plus bounded centroid control; B contrasts KL and KL+complete CE. Probe data are optimized, not a hidden holdout. PV-inspired adaptation, not claimed algorithmic novelty.",
                    "gate": "R43 MEASURED: all-code pilot stopped; MLP continuation stops288. Selected MLP/GDN/center main113/169/184 vs CE217; centers validation-10.4% still loses33 answers. Reject exact A recipes, not all discrete learning. B KL70 swaps gives510main/85.875% GSM vs whole501/84.625; clustered gain inconclusive. CE69 swaps no gain. Both fit1716.3MB without rollback. Retained hidden8's independent transfer improves A shortlist; no new algorithmic frontier. Research paused for midsemester.",
                },
                {
                    "label": "Paired-trajectory disturbance compensation (R35)",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Round 35 used complete paired teacher/student sequences and local/paired/tail/guard rank-16 residuals. The paired and tail arms moved over 3.14B weights but lost 21/25 net checkpoint answers.",
                    "gate": "FAILED for independent linear residual fitting (p=.00646/.00102). This does not close direct native recurrent-state supervision or failure-conditioned trajectory training.",
                },
                {
                    "label": "One-layer lookahead plus native GDN transition fidelity",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "R37 fixed-rate LoRA surrogate failed: hidden hard-dev37 vs42; GDN readout nominee loses23/12 RIMO answers and increases truncation. Native recurrent matrices and direct-code lookahead were not implemented by this surrogate.",
                    "gate": "Do not repeat the nine-failure/247-anchor recipe. Faithful direct-code lookahead remains untested, not validated; it needs a changed representation/training population and generation evidence.",
                },
                {
                    "label": "HART-Q hazard-aware recurrent trajectory quantization",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "R37 UNDERPOWERED: only9 unique failed training examples and247 anchors. HART hard-dev39/37 vs R34 42; validation improves only0.24/0.33%. All BF16 adapters change weights; no learned frontier or novelty established.",
                    "gate": "Reopen with a larger diverse failure population and verifier-correct continuations at actual failed prefixes. Never interpret a warning plus six completed jobs as an adequately powered test, or run another same-data weight sweep.",
                },
                {
                    "label": "Round-24 recurrence-aware ternary STE proxy",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Quantize a whole GDN group against teacher trajectories rather than correcting each projection after the fact. Recent ternary SSM work reports that post-hoc Transformer corrections fail because recurrence accumulates error and identifies zero-ratio collapse as a training instability to monitor.",
                    "gate": "FAILED SIZE GATE: recurrence drift improved 67.72%, but the projected representation is 919.5 MB and cannot enter A.",
                },
                {
                    "label": "CKA-QAD plus GDN state-trajectory alignment",
                    "status": "OPEN",
                    "bucket": "B/A",
                    "note": "Round 31's response-aligned hidden horizons 8/16/24/32 score only .833 at n=30. That bounded hidden-state bridge is closed; it was not direct recurrent-state supervision.",
                    "gate": "Require repeated physical n=560 improvement over fresh R13 plus healthier matched 65k termination before any direct GDN-state expansion.",
                },
                {
                    "label": "KLT variance alignment for recurrent projections",
                    "status": "DEAD",
                    "bucket": "A/B",
                    "note": "Round 25's real-GDN covariance rotation worsened MSE by 5.74%; candidate NMSE was .388287.",
                    "gate": "FAILED: covariance alignment is not the missing recurrent quantization coordinate system.",
                },
                {
                    "label": "Arbitrary GDN channel pruning",
                    "status": "DEAD",
                    "note": "It can violate head grouping, recurrence layout and optimized-kernel shapes; only whole coupled structures are admissible.",
                },
                {
                    "label": "Direct LTI balanced-truncation formula",
                    "status": "DEAD",
                    "note": "Qwen's gated delta rule is input-selective and nonlinear, not the diagonal LTI system assumed by the closed form.",
                },
            ],
        },
        "sources": [
            ("Nonlinear balanced reduction", "https://arxiv.org/abs/2207.14387"),
            ("Relational knowledge distillation", "https://arxiv.org/abs/1904.05068"),
            ("Balanced truncation for S4", "https://arxiv.org/abs/2402.15993"),
            ("Qwen3.5 architecture", "https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modular_qwen3_5.py"),
            ("Ternary Mamba", "https://arxiv.org/abs/2606.18114"),
            ("MambaQuant", "https://arxiv.org/abs/2501.13484"),
            ("CKA-QAD", "https://arxiv.org/abs/2606.05682"),
            ("EoRA activation-weighted compensation", "https://arxiv.org/abs/2410.21271"),
            ("ResComp accumulated residual targets", "https://arxiv.org/abs/2604.07955"),
            ("LAQuant one-layer lookahead", "https://arxiv.org/abs/2605.08755"),
            ("ReQAT trace alignment", "https://arxiv.org/abs/2606.15682"),
            ("Extreme low-bit trajectory failures", "https://arxiv.org/abs/2606.02011"),
        ],
    },
    {
        "name": "Computer systems, databases and codecs",
        "root": {
            "label": "Borrow indexing, matching and scalable-codec structures",
            "status": "BUILT",
            "note": "The remaining distinct metadata and vector-code premises now have frozen Round-25 gates; exact duplicates are closed.",
            "children": [
                {
                    "label": "Permutation-aligned inter-layer codec",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Exploit exact MLP neuron permutation symmetry before keyframe-plus-residual coding; this changes Round 10's failed premise.",
                    "gate": "FAILED Round 24: the signature-aligned predictive residual improved activation MSE only 13.35%, below the frozen 25% promotion threshold.",
                },
                {
                    "label": "Succinct adaptive sparse residuals",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25's binary base plus gap-coded exceptions lowers matched-budget MSE by 61.18%, clearing the relative gate. Absolute NMSE is .117658 and output cosine .940800.",
                    "gate": "FAILED Round 26: legal 814.473/824.221 MB artifacts both score 0/12, zero parse and full truncation despite a 68.95% bridge gain.",
                },
                {
                    "label": "Optimized product quantization",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25's OPQ candidate worsened activation-weighted MSE by 10.68%; NMSE was .494201.",
                    "gate": "FAILED against matched PQ; the learned rotation is closed.",
                },
                {
                    "label": "Fractional-bit trellis palette",
                    "status": "OPEN",
                    "bucket": "A/B",
                    "note": "R48 actual untuned QTIP3INST/V1 advances B:516/560 main,370/400 GSM,989/1024 fresh vs tile507/343/949. Contest69vs71/126 does not improve. C complementary, cold A0. YAQA/EXL3 and full tuning remain open; arbitrary fractional rates are not assumed.",
                    "gate": "MEASURED CANONICAL B GAIN. The R24 proxy was not a QTIP negative result. R49 spends real headroom and tests fixed-code diagonal recovery; no novel-algorithm or method-exhaustion claim.",
                    "children": [
                        {
                            "label": "Precision reinvestment and diagonal system identification (R49)",
                            "status": "BUILT",
                            "bucket": "A/B/C",
                            "note": "16 configurations combine exact same-source role-specific QTIP/HQQ code splices, native mixed GPTAQ4/8 and learned input/output channel gains. This optimizes the successful representation, not another old-parent adapter sweep.",
                            "gate": "R49 MEASURED: B out4 gains7contest responses,6AIME+1HMMT; loses5main. Complementary C results. All4cold A fail. Not full upstream QTIP tuning or novelty.",
                        },
                        {
                            "label": "Trainable state palette and dense task supervision (R51)",
                            "status": "BUILT",
                            "bucket": "B",
                            "note": "Expand fixed3INST to a charged per-projection LUT; learn all entries and SU/SV with dense completion CE, paths frozen. Exact initial BF16 parent; analytic transform adjoint avoids large intermediate graphs.",
                            "gate": "UNMEASURED: full physical package/HMMT63 and independent hard confirmation. This is not official HYB, PV-Tuning or YAQA.",
                        },
                        {
                            "label": "Round24 parity-lattice proxy only",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "Measured local activation error gain75.40%, recurrence gain45.92%, then0/30 whole-model. This closes that proxy recipe, not QTIP, YAQA, EXL3 or all lattice methods.",
                        },
                    ],
                },
                {
                    "label": "Canonical additive/vector codebooks plus PV-Tuning",
                    "status": "OPEN",
                    "bucket": "A/B",
                    "note": "R11 cold weight-only VQ and R43 PV-inspired scalar proposals were not faithful AQLM/PV-Tuning or VPTQ. R51 adds pinned AQLM and global author PV numerical adapters.",
                    "gate": "BUILT/unmeasured for AQLM/PV; OPEN for VPTQ. Bounded calibration and one epoch cannot exhaust a family.",
                    "children": [{
                        "label": "R51 upstream AQLM full-XTX plus dense codebook learning",
                        "status": "BUILT",
                        "bucket": "A/B",
                        "note": "Residual k-means, full input-covariance fitting and beam reassignment on all200 native projections. A3/B6books per16weights,4/8attention; then dense CE learns books/scales. Layer-bounded moments and projection resume.",
                        "gate": "UNMEASURED: actual864/1728MB ceilings and HMMT before/after training; no positive-score gate hiding an A recovery. Native source/embedding mixture disclosed, not paper-identical reproduction.",
                    }, {
                        "label": "R51 global PV-Tuning with fixed-code8k controls",
                        "status": "BUILT",
                        "bucket": "A/B",
                        "note": "Author StraightThroughAdamW updates every native projection from whole-model dense task gradients, including latent weights/books/scales and integer assignments. CPU masters/moments, GPU forward/backward and beam; changed codes recorded.",
                        "gate": "BUILT/unmeasured; exact physical BF16 exports and HMMT before/after. Not the paper's training scale or data recipe.",
                    }],
                },
                {
                    "label": "ASTC 6×6 fixed-block weight texture",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Round 28's representative fixed-block screen reaches NMSE .03130 and improves matched MSE 57.35%; this earns one whole-model physical promotion.",
                    "gate": "ROUND 29 PHYSICAL CLOSE: ASTC-20 scores 966/1120 versus matched R13 968/1120 and has worse termination; ASTC-50 is 12.90 MB oversize. Near-neutral, not a frontier.",
                },
                {
                    "label": "SLiM joint 2:4 W4 plus analytic low-rank correction",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Round 28's representative 2:4-plus-correction screen reaches NMSE .05586 and improves matched MSE 12.98%. It remains distinct from plain pruning and unstructured residuals.",
                    "gate": "FAILED WHOLE MODEL: charged rank-8/rank-32 artifacts fit but score 1/30 and 0/30; slightly lower rank-32 RMSE does not restore coherence.",
                },
                {
                    "label": "PATCH adaptive dense/2:4 tile allocation",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Select dense W4 for the 20% of 64x128 tiles with the highest activation-weighted sparse penalty and use 2:4 W4 elsewhere, then add a charged low-rank recovery term.",
                    "gate": "FAILED WHOLE MODEL: rank 32 rises to 6/30 from rank 8's 1/30 but remains incoherent; close minor rank/tile-fraction sweeps of this port.",
                },
                {
                    "label": "HyperQuant transform–lattice–Rice pipeline",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "Faithfully combine randomized tile transforms, optimal lattices, bit stripping and Rice entropy coding; Round 24 tested only a parity-lattice proxy.",
                    "gate": "Wait for usable implementation or reproduce one complete tile codec; charge variable streams, scales, seeds and tables.",
                },
                {
                    "label": "Exact substring deduplication / grammar coding",
                    "status": "DEAD",
                    "note": "Independent dense tensors should have negligible exact repetition; no GPU work unless a byte audit finds >2% duplication.",
                },
                {
                    "label": "Bloom-filter residual positions",
                    "status": "DEAD",
                    "note": "False positives make reconstruction inexact and offer no advantage over succinct exact sets.",
                },
            ],
        },
        "sources": [
            ("Git Re-Basin", "https://arxiv.org/abs/2209.04836"),
            ("Elias–Fano indexes", "https://arxiv.org/abs/1206.4300"),
            ("SqueezeLLM", "https://proceedings.mlr.press/v235/kim24f.html"),
            ("SpQR", "https://arxiv.org/abs/2306.03078"),
            ("Optimized product quantization", "https://openaccess.thecvf.com/content_cvpr_2013/html/Ge_Optimized_Product_Quantization_2013_CVPR_paper.html"),
            ("QTIP", "https://arxiv.org/abs/2406.11235"),
            ("YAQA", "https://github.com/Cornell-RelaxML/yaqa-quantization"),
            ("EXL3", "https://github.com/turboderp-org/exllamav3"),
            ("AQLM / PV-Tuning", "https://github.com/Vahe1994/AQLM"),
            ("VPTQ", "https://github.com/microsoft/VPTQ"),
            ("Q-Palette", "https://arxiv.org/abs/2509.20214"),
            ("Apple ASTC model compression", "https://machinelearning.apple.com/research/apple-foundation-models-2025-updates"),
            ("ARM ASTC format", "https://github.com/ARM-software/astc-encoder/blob/main/Docs/FormatOverview.md"),
            ("SLiM", "https://github.com/Paramathic/slim"),
            ("HyperQuant", "https://arxiv.org/abs/2606.23406"),
        ],
    },
    {
        "name": "Physics and quantum many-body methods",
        "root": {
            "label": "Use symmetry and tensor-network structure",
            "status": "BUILT",
            "note": "Every tensor-network and symmetry leaf is measured or has a bounded real-Qwen Round-25 rank/energy gate.",
            "children": [
                {
                    "label": "Exact SwiGLU gauge fixing",
                    "status": "DEAD",
                    "bucket": "C",
                    "note": "Round 12 gauge C scored .909 versus ordinary short C .916; balanced source tied ordinary at .914.",
                    "gate": "FAILED to improve n=560 accuracy; preserve as a closed exact-symmetry result.",
                },
                {
                    "label": "Tensor-train / matrix-product-state embedding",
                    "status": "DEAD",
                    "bucket": "A/B",
                    "note": "Round 25 physically charged the rank family on real embedding rows; the best NMSE was .491913.",
                    "gate": "FAILED far above the .02 token-fidelity prerequisite.",
                },
                {
                    "label": "Symmetry-aligned depth Haar / renormalization codec",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25 found only 34.94% of aligned depth energy in the first eight Haar planes.",
                    "gate": "FAILED the frozen 90% concentration prerequisite; no depth codec is justified.",
                },
                {
                    "label": "Full MPO/MERA replacement",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25's charged rank proxy gained 44.47% relative MSE but retained .149813 absolute NMSE.",
                    "gate": "FAILED the .05 coherence gate; relative improvement from a weak baseline is insufficient.",
                },
                {
                    "label": "Round-24 E8-inspired parity-lattice premise screen",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "A deterministic 8-vector even-parity code tests whether lattice coupling pays for its 0.125-bpw parity stream. It does not implement QuIP#'s incoherence transform or E8P table.",
                    "gate": "FAILED WHOLE MODEL: 75.40% activation-MSE and 45.92% recurrence gains promoted it, then generation scored 0/30 with zero parse.",
                },
            ],
        },
        "sources": [
            ("TensorGPT", "https://arxiv.org/abs/2307.00526"),
            ("Model fusion via optimal transport", "https://proceedings.neurips.cc/paper/2020/hash/fb2697869f56484404c8ceee2985b01d-Abstract.html"),
            ("Learnable wavelet weight compression", "https://arxiv.org/abs/2004.09569"),
            ("MPO neural compression", "https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.2.023300"),
            ("QuIP# E8 lattice codebooks", "https://arxiv.org/abs/2402.04396"),
        ],
    },
    {
        "name": "Applied mathematics and optimization",
        "root": {
            "label": "Exploit exact invariances before low-dimensional approximation",
            "status": "BUILT",
            "note": "Round 30 closes its offline structured recovery and Round 32 its prefix OPD contract. Round 33 fixes greedy replay but does not validly test preference learning; the corrected large-population lane remains open.",
            "children": [
                {
                    "label": "Full-weight fixed-grid quantization-aware distillation",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "R28's exact global schedules select step zero and change no deployed code; retain that negative, not a family-wide closure. R48 proposes persistent-optimizer full-parameter standard-QAT versus QUASAR at matched exposure and budget, plus actual EfficientQAT stages.",
                    "gate": "R51 BUILT/unmeasured: all32-layer full-master Block-AP then dense E2E, with1/4-layer windows. B author EfficientQAT affine core; A native ternary-tree adaptation. Not large-scale fixed-grid pretraining or paper-identical ReasoningQAT. R48 attributed QUASAR/Nota weights were not our training; R47 frozen-base outcome recipe lost broadly.",
                    "children": [
                        {
                            "label": "Round28 global fixed-grid schedules",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "Every measured global arm selected step zero, changed no deployed codes and left held-out JSD unchanged; repeated n=560 stayed below R13. Do not rerun the same schedule under a new name.",
                        },
                        {
                            "label": "StableQAT backward estimator",
                            "status": "DEAD",
                            "bucket": "B/A",
                            "note": "Round 28 matches fixed-scale and code-plus-scale Fourier surrogates against STE at identical data/grid initialization.",
                            "gate": "FAILED AS TESTED: local Fourier moves 3/1 codes and global Fourier arms retain step zero; do not run another estimator/seed sweep.",
                        },
                        {
                            "label": "Low-entropy and student-prefix reasoning repair",
                            "status": "OPEN",
                            "bucket": "B",
                            "note": "Weight confident symbolic decisions and train on prefixes visited by the quantized student after ordinary QAD proves healthy.",
                            "gate": "NOT ESTABLISHED: the R28 healthy-QAD precondition failed; this did not test every low-entropy objective. R48 includes an explicitly adapted component contrast, not a full ReQAT reproduction.",
                        },
                    ],
                },
                {
                    "label": "Hybrid-aware structured prune → KD → W4",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Round 30 trains the coherent width-7296 subnet through exact-code, geometry-guarded, continuous-repack and progressive paths.",
                    "gate": "FAILED: continuous JSD improves the offline proxy 37.3% and moves 3.40% of codes, yet scores 926/1120 versus unrecovered width 937 and R13 965. Reopen only with student-visited long-horizon supervision.",
                },
                {
                    "label": "Faithful reasoning-domain one-layer-lookahead QAT",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "LAQuant's layer-wise loss measures a quantized block only after the next teacher block, avoiding end-to-end softmax-Fisher dilution while learning where local error lands. This was not the Round-28 local/global QAD objective.",
                    "gate": "Implement Eq. 7 faithfully on the deployed W4/mixed grid with student-prefix inputs and reasoning-domain calibration. Require physical generation over matched R34, not just lower lookahead loss.",
                },
                {
                    "label": "Trace-aligned QAT plus selective entropy minimization",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "ReQAT reports that repeatedly revisiting aligned traces concentrates gradients on vulnerable low-entropy positions. Round 33 had one pair per pure preference arm and an 8k crop, so it did not test this premise.",
                    "gate": "Use a pre-frozen problem split, actual late/divergence windows and a viable lookahead-QAT cold start. The extra loss must beat lookahead alone on paired hard generation.",
                },
                {
                    "label": "Canonical VQRound / ADMM-Q code optimizer controls",
                    "status": "OPEN",
                    "bucket": "B/A",
                    "note": "VQRound learns a compact vectorized rounding codebook across layers; current ADMM-Q adds constraint scheduling, preconditioning, grid refresh and pair-swap search. These are materially different from the project's bounded vector and NanoQuant-inspired screens.",
                    "gate": "First beat STE on matched lookahead/state objectives, then repack and run generation. Do not infer success from WikiText perplexity or a local matrix alone.",
                },
                {
                    "label": "ReRound midpoint reconstruction guidance",
                    "status": "OPEN",
                    "bucket": "B",
                    "note": "Use a conditional diffusion reconstruction only to choose ambiguous integer rounding near interval midpoints, followed by singular-spectrum selection. It is creative but less causally matched to the present termination failure than lookahead/HART-Q.",
                    "gate": "A representative matrix and one complete GDN group must beat VQRound and ordinary lookahead before whole-model diffusion work.",
                },
                {
                    "label": "Reliability-aware on-policy distillation",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Round 32 completes replication, prefix/late weighting, confidence filtering, verifier-routed rescue and a second identity-policy iteration under one matched 3k-prefix contract.",
                    "gate": "FAILED AS A FRONTIER: replication and frozen R31 tie at 972/1120 versus R13 966 (p=.637); the training contract is mismatched to deployed policy and horizon.",
                    "children": [
                        {
                            "label": "IW/PW competing position priors",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "IW pools .860 at n=100; late-within-prefix scores .833 at n=30 with .133 truncation.",
                            "gate": "CLOSED for the first-3072-token horizon. This did not test the actual 20k–65k answer/termination region.",
                        },
                        {
                            "label": "FiRe confidence and outcome-routed rescue",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "Teacher provides 56 verified rescues, but FiRe pools .860 at n=100 and coarse rescue stops after .900 n=30.",
                            "gate": "CLOSED under early-prefix supervision; a future return must apply outcome credit at the divergence/answer region and exclude teacher-wrong paths.",
                        },
                        {
                            "label": "Deterministic long-horizon measurement",
                            "status": "BUILT",
                            "bucket": "B",
                            "note": "Round 33 default same-seed replay has 0/100 exact responses and 18 flips. Single-process non-eager vLLM matches 100/100, including a changed seed at temperature zero.",
                            "gate": "ADOPTED. Eager remains only 15/30 exact; serialization is exact but slow. One deterministic generation per example plus paired statistics, not seed pseudoreplication.",
                        },
                        {
                            "label": "Deployment-matched late-trajectory credit",
                            "status": "OPEN",
                            "bucket": "B",
                            "note": "Round 33 collected only 33 unique failures; its validation split left one training pair per pure preference arm. Prefix cropping then omitted true 32k loop tails.",
                            "gate": "NOT FALSIFIED: exact artifacts lose to R13, but SimPO/anchoring/unlikelihood need a shared <=20% split, enough distinct negatives and actual failure-tail supervision before method closure.",
                        },
                        {
                            "label": "Large disjoint edge pool with correct-base trust region",
                            "status": "OPEN",
                            "bucket": "B",
                            "note": "After Round 34 capacity evidence, collect stochastic verifier-scored training rollouts and compare random RFT, Recover-LoRA selective KD, OXA confidence-selected MLE, corrected DPO and TrajFusion.",
                            "gate": "No new data/training is hidden in R34. Freeze common examples/split, preserve corrective suffixes, audit loss-active rows and require deterministic generation gains over the retained physical base.",
                        },
                        {
                            "label": "R35 protected paired-state residual regression",
                            "status": "DEAD",
                            "bucket": "B",
                            "note": "FAILED system-identification hypothesis: regress teacher-minus-student outputs on compressed inputs at true head/middle/tail positions. Paired/tail lose 21/25 net at n560 (p=.00646/.00102); local/guard also regress.",
                            "gate": "Closed for independent linear residual fitting: >3.14B weights move from 1,920 positions and autoregressive behavior degrades. Only 9/384 student rollouts fail, so this does NOT close large failure-conditioned preference learning or native recurrent-state objectives.",
                        },
                        {
                            "label": "R36 quantizer-expert architecture crossover",
                            "status": "BUILT",
                            "bucket": "B",
                            "note": "R38 fresh Omni confirms x_gdn +18/300 at both seeds, mean45.5% vs39.5%; truncation44.2%->26.0%. R37 exposed RIMO/contest also improve. Retain as neutral-T1 reference; Qwen main still favors R34 and this is not a new quantizer.",
                            "gate": "Not universal promotion: Qwen main -10/560 misses frozen safety by2 answers. Both hard populations previously exposed. Confirm the policy trade-off on sealed math; do not generalize the failed early graft to every architecture crossover.",
                        },
                    ],
                },
                {
                    "label": "LiftQuant dimensional lifting",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Lift short vectors into larger binary sign vectors and decode through a shared projection. Distinct from NanoQuant low-rank binary bases; official Qwen3.5 and BitBLAS paths exist.",
                    "gate": "FAILED BOUNDED PORT: Round 28 NMSE .09027 and MSE 83.23% worse than its matched control; no whole-model artifact earned.",
                },
                {
                    "label": "SchurQuant discrete residual optimization",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Schur complements, quantized-prefix reconstruction, residual-add targets and teacher-decision weighting directly address local-MSE/model-quality mismatch.",
                    "gate": "FAILED BOUNDED PORT: Round 28 NMSE .22727 and MSE 199.36% worse; no full-model promotion.",
                },
                {
                    "label": "Function-preserving signed transform",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Round 28 tests a bounded signed reparameterization on the shared real-Qwen field.",
                    "gate": "FAILED: NMSE .06381 with no MSE improvement over the matched representation.",
                },
                {
                    "label": "Causal super-weight preservation",
                    "status": "DEAD",
                    "bucket": "B",
                    "note": "Round 28 protects the bounded set of weights with the largest measured causal leverage.",
                    "gate": "FAILED PROMOTION: NMSE .06193 and only 1.78% MSE improvement, below the frozen screen threshold.",
                },
                {
                    "label": "Round-24 signature-aligned predictive residual",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Match same-shaped MLP rows by deterministic signatures before anchor-plus-residual prediction; this is a cheap alignment premise, not an optimal-transport solver.",
                    "gate": "FAILED PROMOTION: only 13.35% activation-MSE and 6.67% recurrence gains, below the frozen threshold.",
                },
                {
                    "label": "Round-24 two-sided diagonal K-FAC premise screen",
                    "status": "DEAD",
                    "bucket": "B/C",
                    "note": "Round 17 used diagonal output sensitivity only. KronQ instead combines input activation covariance and output-gradient covariance, rotates both matrix axes, and allocates precision by their Kronecker traces; its solver needs one extra backward capture rather than full retraining.",
                    "gate": "FAILED: activation MSE worsened 71.60% and recurrence drift worsened 28.68% on the matched Qwen3.5 screen.",
                },
                {
                    "label": "Global multiple-choice bit knapsack",
                    "status": "BUILT",
                    "bucket": "A/B/C",
                    "note": "Round 13's per-tensor allocator passed and Round 14's block-64 refinement established the C=.929 frontier.",
                    "gate": "PASSED at block64; reject finer selectors unless larger/bootstrap sensitivity reverses the measured .925/.921 regression.",
                    "children": [
                        {
                            "label": "Bootstrap sensitivity consensus",
                            "status": "BUILT",
                            "bucket": "C",
                            "note": "Independent block-64 seeds score .930/.927 and validate the mechanism; equal-mean consensus scores .920 and block32/128 score .918.",
                            "gate": "Replication PASSED. Consensus and alternate block sizes are rejected; physical exact-code export remains open.",
                        }
                    ],
                },
                {
                    "label": "Structured residual reconstruction",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 13 preserves rank-4/rank-8 MLP subspaces in BF16 and ternarizes only each matrix residual.",
                    "gate": "FAILED Round 13: rank 4/8 slightly lowered weight error but both scored zero/zero-parse at n=12.",
                },
                {
                    "label": "GSQ learned discrete grid",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Local layer-output learning improved four-level coherence, but it remained 0/12 and 195 MB over A; ternary/binary were zero-parse.",
                    "gate": "FAILED as a local objective. Global reasoning-aware distillation is a different open premise.",
                },
                {
                    "label": "Round-25 representative-row 1/2-bit annealing proxy",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25's learned two-bit representative worsened MSE by 250.38%; NMSE was 1.2062.",
                    "gate": "FAILED this proxy parameterization, not all global QAT. R38 separately learns full hybrid-group weights/codebooks then global KL with actual physical exports.",
                },
                {
                    "label": "Round-24 TWLA-inspired asymmetric E2M screen",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "E2M asymmetric ternary relocation plus a Kronecker tri-modal rotation directly attacks the zero-parse ternary cold start. The released implementation supports Qwen3. At 1.58 bits, the 3.565B major body is about 704 MB; adding the project's roughly 87 MB fixed floor leaves about 49 MB below A before method metadata.",
                    "gate": "FAILED: only 5.23% local gain and the projected representation is 79.5 MB outside Bucket A.",
                },
                {
                    "label": "Round-24 NanoQuant-inspired binary ADMM screen",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "A calibration-only mixture of low-rank binary bases with ADMM initialization and block/model reconstruction. Official code supports Qwen3 and 1.0/0.8/0.55 effective bpw, provides Qwen3-4B results and binary CUDA kernels.",
                    "gate": "FAILED WHOLE MODEL: 39.12% activation-MSE and 37.47% recurrence gains promoted it, then generation scored 0/12 with 100% truncation.",
                },
                {
                    "label": "LittleBit-2 latent binary geometry alignment",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25's Joint-ITQ variant improves matched SVD-sign MSE by 14.95%, below the required 25%; absolute NMSE is .612570.",
                    "gate": "FAILED: close this latent binary geometry route before whole-model QAT.",
                },
                {
                    "label": "Round-24 ExTernD-inspired ternary factor screen",
                    "status": "DEAD",
                    "bucket": "C",
                    "note": "Factor W as ternary B diag(D) C with inner rank above full rank so later components monotonically correct earlier residuals. ExTernD directly reports a Qwen3.5-4B conversion around 5.7 effective bpw with WikiText-2 perplexity only 3.2% above BF16; this is a credible C alternative, not an A method.",
                    "gate": "FAILED PROXY: the bounded Qwen3.5 factor transfer caused catastrophic activation and recurrence error, so no whole-model artifact was justified.",
                },
                {
                    "label": "Plain global low rank / unaligned deltas",
                    "status": "DEAD",
                    "note": "Round 10 measured relative errors around 1.36 and zero accuracy; symmetry alignment must materially change the premise.",
                },
                {
                    "label": "Compressed sensing without signal sparsity",
                    "status": "DEAD",
                    "note": "Dense learned weights lack the required known sparse basis; direct sparse residuals are cheaper and testable.",
                },
            ],
        },
        "sources": [
            ("Optimal-transport model fusion", "https://proceedings.neurips.cc/paper/2020/hash/fb2697869f56484404c8ceee2985b01d-Abstract.html"),
            ("Cross-layer equalization", "https://arxiv.org/abs/2008.05767"),
            ("Structured residual reconstruction", "https://arxiv.org/abs/2602.02001"),
            ("Reasoning-QAT", "https://arxiv.org/abs/2601.14888"),
            ("KronQ", "https://arxiv.org/abs/2607.07964"),
            ("TWLA", "https://arxiv.org/abs/2606.13054"),
            ("NanoQuant", "https://arxiv.org/abs/2602.06694"),
            ("LittleBit", "https://arxiv.org/abs/2506.13771"),
            ("ExTernD", "https://arxiv.org/abs/2607.13511"),
            ("Qwen3.5-4B fixed-grid QAD", "https://arxiv.org/abs/2607.04244"),
            ("StableQAT", "https://arxiv.org/abs/2601.19320"),
            ("Minitron-SSM", "https://arxiv.org/abs/2504.11409"),
            ("LiftQuant", "https://arxiv.org/abs/2606.04050"),
            ("SchurQuant", "https://arxiv.org/abs/2608.15567"),
            ("SimPO", "https://arxiv.org/abs/2405.14734"),
            ("Unlikelihood training", "https://arxiv.org/abs/1908.04319"),
            ("Recover-LoRA", "https://arxiv.org/abs/2606.04238"),
            ("OXA", "https://arxiv.org/abs/2603.16206"),
            ("TrajFusion", "https://arxiv.org/abs/2602.04391"),
            ("LAQuant", "https://arxiv.org/abs/2605.08755"),
            ("ReQAT", "https://arxiv.org/abs/2606.15682"),
            ("VQRound", "https://arxiv.org/abs/2602.02151"),
            ("ADMM-Q", "https://arxiv.org/abs/2605.11222"),
            ("ReRound", "https://arxiv.org/abs/2608.11045"),
        ],
    },
    {
        "name": "Neuroscience and biology",
        "root": {
            "label": "Preserve task-stable synapses, not merely large residuals",
            "status": "BUILT",
            "note": "The distinct importance premises are measured; the remaining termination variant is closed as a duplicate of stronger gradient and causal tests.",
            "children": [
                {
                    "label": "Fisher/SI synaptic-consolidation residual",
                    "status": "DEAD",
                    "bucket": "C first; then A/B",
                    "note": "Round 17's diagonal completion-loss Fisher allocation scores .912 at 3.350 GB and .925 at 3.359 GB, below raw physical .932.",
                    "gate": "FAILED as a replacement global allocator. Fisher may rank an upgrade-only side stream, but that is a new nested premise.",
                },
                {
                    "label": "Answer/termination engram",
                    "status": "DEAD",
                    "bucket": "B/C",
                    "note": "Separate importance from answer and stop-token gradients to protect the failure mode that dominates viable models.",
                    "gate": "CLOSED: Round 19 directly tested EOS-gradient and final-answer Fisher rankings (.927/.923), neither beating R16 .932; Round 15 boundary proxies also failed.",
                    "children": [
                        {
                            "label": "Reasoning-boundary activation proxy",
                            "status": "DEAD",
                            "bucket": "B/C",
                            "note": "Round 15's C boundary blend scores .912 and B boundary recovery .838; neither beats its matched baseline.",
                            "gate": "FAILED as a first/last-position proxy. Gradient-level attribution would be a materially different premise.",
                        }
                    ],
                },
                {
                    "label": "Magnitude-only 'important synapse' proxy",
                    "status": "DEAD",
                    "note": "It collapses the biological premise back into ordinary outlier retention; must remain a matched control only.",
                },
            ],
        },
        "sources": [
            ("Elastic Weight Consolidation", "https://doi.org/10.1073/PNAS.1611835114"),
            ("Synaptic Intelligence", "https://proceedings.mlr.press/v70/zenke17a"),
        ],
    },
    {
        "name": "Computational chemistry and sparse dictionaries",
        "root": {
            "label": "Replace dense interactions with compact shared factors",
            "status": "BUILT",
            "note": "Both distinct shared-factor premises now have bounded real-Qwen Round-25 kill gates.",
            "children": [
                {
                    "label": "Tensor-hypercontracted SwiGLU",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25's complete real-Qwen bounded reconstruction produced NMSE .077045.",
                    "gate": "FAILED the .05 one-layer output gate.",
                },
                {
                    "label": "Global sparse tile dictionary",
                    "status": "DEAD",
                    "bucket": "A",
                    "note": "Round 25's charged shared 8x8 dictionary produced mean activation NMSE .669986.",
                    "gate": "FAILED far above the .05 gate; global tile sharing is closed.",
                },
                {
                    "label": "Unstructured tensor SVD",
                    "status": "DEAD",
                    "note": "Without orbital/tile structure it repeats the low-rank failure already measured in Round 10.",
                },
            ],
        },
        "sources": [
            ("Least-squares tensor hypercontraction", "https://pubmed.ncbi.nlm.nih.gov/23248986/"),
            ("K-SVD", "https://freddy.cs.technion.ac.il/wp-content/uploads/2017/12/K-SVD-An-Algorithm-for-Designing-Overcomplete.pdf"),
            ("Lexico universal dictionaries", "https://proceedings.mlr.press/v267/kim25ae.html"),
        ],
    },
]


def render_node(node: dict, prefix: str = "", is_last: bool = True, is_root: bool = False) -> list[str]:
    connector = "" if is_root else ("`-- " if is_last else "|-- ")
    bucket = f"  [bucket {node['bucket']}]" if node.get("bucket") else ""
    lines = [f"{prefix}{connector}{MARK[node['status']]} {node['label']}{bucket}"]
    child_prefix = prefix + ("" if is_root else ("    " if is_last else "|   "))
    children = node.get("children", [])
    if node.get("note"):
        gutter = "|   " if children else "    "
        lines.append(f"{child_prefix}{gutter}  why: {node['note']}")
    if node.get("gate"):
        gutter = "|   " if children else "    "
        lines.append(f"{child_prefix}{gutter}  gate: {node['gate']}")
    for index, child in enumerate(children):
        lines.extend(render_node(child, child_prefix, index == len(children) - 1))
    return lines


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sections = []
    for field in FIELDS:
        tree = "\n".join(render_node(field["root"], is_root=True))
        sources = ", ".join(f"[{label}]({url})" for label, url in field["sources"])
        sections.append(f"## {field['name']}\n\n```text\n{tree}\n```\n\nSources: {sources}.")

    OUTPUT.write_text(
        "# Out-of-the-box compression tree\n\n"
        "Cross-domain ideas for compressing Qwen3.5-4B on the math task. This is a\n"
        "research decision forest, not a list of claims: every open idea has a\n"
        "project-specific byte premise and a kill gate before expensive generation.\n\n"
        "Auto-generated by `scripts/render_out_of_box.py`; edit the trees there, then\n"
        "rerun the renderer. Keep failed ideas visible so later rounds do not silently\n"
        "repeat them. Round notes preserve their decision-time status, including\n"
        "the midsemester pause. R48 is reviewed: actual untuned QTIP advances B; cold A fails.\n"
        "R49 reviewed: out4 is useful. R50 learning regresses; retained parents unchanged.\n"
        "R51 dense/LUT/AQLM/PV/full-block QAT built, unmeasured.\n"
        "YAQA and other unported methods remain open. A failed proxy does not close its\n"
        "named upstream algorithm; see the [coverage audit](PTQ-COVERAGE-AUDIT-2026-10-25.md).\n"
        "For current releases and decisions, see [the handoff](../HANDOFF.md).\n\n"
        "`[+]` built into a round &nbsp; `[ ]` researched/open &nbsp; `[x]` rejected by\n"
        "evidence or a mismatched premise\n\n"
        "Current built transfers: exact entropy audit, tokenizer-predictive embedding\n"
        "fill, exact SwiGLU gauge fixing, fixed Hadamard coefficient codecs,\n"
        "activation-weighted allocation, structured-residual ternary, and asymmetric\n"
        "input/output vocabulary storage.\n\n"
        + "\n\n".join(sections)
        + "\n"
    )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
