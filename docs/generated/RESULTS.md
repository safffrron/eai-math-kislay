# Results ledger

One row per **checkpoint**. Sweeps and ablations live in `experiments/`.

**Generated file — do not edit.** Rebuild with `python scripts/results.py`.
Source of truth is one file per checkpoint under `experiments/records/`, so two
machines recording different results never touch the same file.

Eval: `gate` (MATH-500 levels 4-5, n=100), 32,768-token cap, greedy. Size is the
compressed size from the quantization recipe; `pack.py` verifies those are real
bytes to 0.0%.

Noise floor ~±5 points unpaired — use `scripts/05_compare_runs.py` for paired
McNemar before believing a small delta.


| checkpoint | size GB | bpw | acc | trunc | mean tok | notes |
|:--|--:|--:|--:|--:|--:|:--|
| bf16_rp110 | 8.41 | 16.00 | 0.900 | 0.070 | 10974 | bf16 at rp=1.10 — identical to w16 on all three metrics, so the quantize/save/load path is exactly lossless |
| bf16_rp120 | 8.41 | 16.00 | 0.940 | 0.060 | 10491 | **REFERENCE** bf16 at its actual optimum, rp=1.20. acc|finished 1.000 |
| r16_b_adapt_uniform_bf16_checkpoint | 8.41 | 16.00 | 0.879 | 0.064 | 8419 | Round-16 diagnostic only: merged hard-target adapter before re-GPTQ; ties B frontier accuracy but is not compressed |
| bf16-greedy-nopenalty | 8.41 | 16.00 | 0.620 | 0.460 | 20353 | same weights, no penalty — decoding is worth ~+30 pts |
| w16 | 8.41 | 16.00 | 0.900 | 0.070 | 10974 | identity check: quantize/save/eval path is lossless |
| r10_a_delta_f2_r64_n30 | 6.49 | 12.35 | 0.000 | 0.567 | 20534 | factor 2/rank 64 delta sharing: finishes 43%, still 0/30 |
| w16_sh2_first_rp12 | 6.43 | 16.00 | 0.000 | 0.230 | 7948 | BF16 2x MLP sharing, first init: finishes 77%, still 0.000 |
| w16_sh2_mean_rp12 | 6.43 | 16.00 | 0.000 | 0.760 | 27216 | BF16 2x MLP sharing, mean init: 0.000. Quantization was not the cause |
| w16_sh4_mean_rp12 | 5.44 | 16.00 | 0.000 | 0.300 | 26120 | BF16 4x MLP sharing, mean init: 0.000; untrained sharing closed |
| mlp4 | 5.05 | 9.60 | 0.900 | 0.100 | 13098 | Red Hat's recipe (GDN untouched). No loss vs w16. |
| r10_a_delta_f8_r64_n30 | 4.99 | 9.48 | 0.000 | 1.000 | 32768 | factor 8/rank 64 delta sharing: 100% truncation, 0/30 |
| r10_a_delta_f8_r32_n30 | 4.93 | 9.38 | 0.000 | 1.000 | 32768 | factor 8/rank 32 delta sharing: 100% truncation, 0/30 |
| r10_a_delta_f8_r16_n30 | 4.90 | 9.32 | 0.000 | 1.000 | 32768 | factor 8/rank 16 size endpoint: 100% truncation, 0/30 |
| gptq_mlp3_descact_rp12 | 4.77 | 9.07 | 0.870 | 0.070 | 12119 | GPTQ MLP@3 with desc_act: ties GAR at 0.870 |
| gptq_mlp3_gar_rp12 | 4.77 | 9.07 | 0.870 | 0.090 | 11716 | GPTQ MLP@3 with GAR: 0.870; 3-bit weights are healthy under calibration |
| mlp4_attn4 | 4.61 | 8.78 | 0.690 | 0.300 | 17938 | full_attn@4 costs 21 pts for 0.44 GB — worst trade found |
| m4l16a16e4 | 4.11 | 7.81 | 0.870 | 0.120 | 13724 | embed@4 free here; GDN and attention untouched |
| r12_paro_int4_checkpoint | 3.82 | 7.27 | 0.886 | 0.104 | 10151 | public Paro method control: 0.886 and repository outside C |
| mlp4_lin8 | 3.62 | 6.89 | 0.720 | 0.290 | 17105 | linear_attn@8 free on top of attn@4 — GDN survives INT8 |
| r19_c_tail_plus_checkpoint | 3.36 | 6.39 | 0.923 | 0.041 | 7573 | Exact R18 map plus 12 independent tail-selected upgrades; rejected despite monotonic precision, 19 incumbent-only vs 6 new-only (p=.014633) |
| r17_c_fisher_b3359_checkpoint | 3.36 | 6.39 | 0.925 | 0.041 | 7431 | Round-17 best challenger; full Fisher at 3.359 GB, statistically tied but below R16 .932 physical frontier |
| r19_c_tail_consensus_checkpoint | 3.36 | 6.39 | 0.923 | 0.045 | 7604 | Geometric consensus of two answer-tail Fisher fields; rejected versus R18 (.946), 21 incumbent-only vs 8 new-only (p=.024120) |
| r18_c_nested_tail_checkpoint | 3.36 | 6.39 | 0.946 | 0.036 | 7280 | Round-18 provisional C frontier; monotonic answer-tail Fisher upgrades over the exact R16 physical allocation, 17 new-only vs 9 old-only (p=.168638) |
| r23_c_r18_tail_checkpoint | 3.36 | 6.39 | 0.918 | 0.064 | 7849 | Round-23 C robustness challenger; checkpoint .918, holdout-best .603 and 8/1 flips vs precommit (p=.039062) |
| r17_c_fisher_sqrt_b3359_checkpoint | 3.36 | 6.39 | 0.921 | 0.052 | 7594 | Round-17 square-root-tempered Fisher at 3.359 GB; no improvement over raw Fisher or R16 frontier |
| r18_c_nested_weight_checkpoint | 3.36 | 6.39 | 0.911 | 0.054 | 7781 | Round-18 monotonic weight-error-ranked enhancement; physical and downgrade-free, but regresses versus R16 .932 |
| r18_c_nested_fisher_checkpoint | 3.36 | 6.39 | 0.925 | 0.046 | 7652 | Round-18 monotonic full-completion Fisher enhancement; physical, but below both R16 and answer-tail Fisher |
| r19_c_tail_rep_checkpoint | 3.36 | 6.39 | 0.914 | 0.052 | 7450 | Independent answer-tail Fisher replication; rejected versus R18 (.946), 26 incumbent-only vs 8 new-only (p=.002935) |
| r18_c_nested_act_checkpoint | 3.36 | 6.39 | 0.909 | 0.052 | 7463 | Round-18 monotonic activation-ranked enhancement; physical and downgrade-free, but regresses versus R16 .932 |
| r17_c_act_b3359_checkpoint | 3.36 | 6.39 | 0.909 | 0.052 | 7463 | Round-17 physical C capacity-only control; fresh activation allocation at 3.359 GB significantly loses to R16 raw physical |
| r19_c_eos_checkpoint | 3.36 | 6.39 | 0.927 | 0.048 | 7574 | EOS-only Fisher allocation; best R19 C row but below R16/R18, 23 incumbent-only vs 12 new-only (p=.089531) |
| r17_c_fisher_b3350_checkpoint | 3.35 | 6.37 | 0.912 | 0.059 | 7568 | Round-17 physical C diagonal completion-Fisher allocation at matched 3.350 GB budget |
| r16_c_physical_pow2_seed1501_checkpoint | 3.35 | 6.37 | 0.923 | 0.055 | 7617 | Round-16 same-byte power-of-two-normalized scale codec; rejected versus raw physical scales |
| r16_c_physical_raw_seed1501_checkpoint | 3.35 | 6.37 | 0.932 | 0.050 | 7543 | Round-16 physical C frontier; seed-1501 block64 allocation packed with ordinary FP16 scales |
| r23_c_r16_raw_checkpoint | 3.35 | 6.37 | 0.918 | 0.054 | 7656 | Round-23 robust block64 comparator; gate-best .970, checkpoint tied R18 at .918, holdout .524 |
| r23_c_w01_block64_checkpoint | 3.35 | 6.37 | 0.929 | 0.046 | 7585 | Round-23 frozen 40% checkpoint winner; holdout .492 significantly loses to R18 .603, so packaging policy remains explicit |
| r14_short_c_block4_checkpoint | 3.35 | 6.37 | 0.921 | 0.048 | 7363 | Round-14 short2500 activation allocation at row block 4; 282624 selector bytes |
| r15_c_boundary_blend_b64_checkpoint | 3.35 | 6.37 | 0.912 | 0.050 | 7591 | Round-15 full/head/tail activation blend at row block 64; position-conditioned proxy rejected |
| r15_c_seq_consensus_b64_checkpoint | 3.35 | 6.37 | 0.920 | 0.059 | 7867 | Round-15 equal-mean sensitivity consensus; row block 64; averaging regressed versus both independent fields |
| r15_c_seq_seed1502_b64_checkpoint | 3.35 | 6.37 | 0.927 | 0.052 | 7833 | Round-15 C replication; independent 96-trace sensitivity seed 1502, row block 64 |
| r14_short_c_block16_checkpoint | 3.35 | 6.37 | 0.925 | 0.046 | 7551 | Round-14 short2500 activation allocation at row block 16; 70656 selector bytes |
| r15_c_seq_consensus_b32_checkpoint | 3.35 | 6.37 | 0.918 | 0.055 | 7703 | Round-15 consensus sensitivity at row block 32; finer allocation did not recover quality |
| r15_c_seq_seed1501_b64_checkpoint | 3.35 | 6.37 | 0.930 | 0.048 | 7589 | Round-15 expanded C frontier; independent 96-trace sensitivity seed 1501, row block 64 |
| r14_short_c_block64_checkpoint | 3.35 | 6.37 | 0.929 | 0.046 | 7622 | Round-14 Bucket-C frontier; short2500 activation allocation at row block 64; 17664 selector bytes |
| r15_c_seq_consensus_b128_checkpoint | 3.35 | 6.37 | 0.918 | 0.046 | 7488 | Round-15 consensus sensitivity at row block 128; fewer selectors but no quality gain |
| r13_orig_c_activation_checkpoint | 3.35 | 6.37 | 0.902 | 0.082 | 9662 | Original-source activation allocation; interaction control |
| r13_orig_c_weight_checkpoint | 3.35 | 6.37 | 0.907 | 0.089 | 9921 | Original-source weight-MSE allocation control |
| r13_short_c_activation_checkpoint | 3.35 | 6.37 | 0.923 | 0.041 | 7817 | Round-13 Bucket-C frontier; short2500 plus activation-weighted per-tensor allocation |
| r13_short_c_weight_checkpoint | 3.35 | 6.37 | 0.914 | 0.050 | 7704 | Matched short-source weight-MSE allocation control |
| m4l8a8e8_g64 | 3.21 | 6.10 | 0.900 | 0.080 | 12752 | g=64 flat (+0.010) for +0.07 GB — finer groups rejected |
| m4l8a16e4_g64 | 3.18 | 6.04 | 0.800 | 0.220 | 16174 | g=64 does not help (−0.080) |
| m5l6a8e8_rp12 | 3.18 | 6.04 | 0.950 | 0.040 | 10336 | 3.18 GB / 0.950 — same score as embed@4 above: embed is free once mlp is 5 |
| m5l6a8e8_rp12_checkpoint | 3.18 | 6.04 | 0.912 | 0.075 | 9478 | RTN g128: mlp5 lin6 attn8 emb8 |
| m4l8a8e8 | 3.14 | 5.98 | 0.890 | 0.110 | 13706 | 3.14 GB / 0.890 at rp=1.10 |
| m4l8a8e8_rp12 | 3.14 | 5.98 | 0.920 | 0.070 | 12064 | 0.890 → 0.920 from rp alone; mlp@4 caps out here regardless of the other bits |
| mlp4_lin4 | 3.12 | 5.93 | 0.460 | 0.600 | 23347 | linear_attn@4 cliff — later shown to be a full_attn@4 artifact |
| m4l8a16e4 | 3.12 | 5.93 | 0.880 | 0.110 | 13990 | linear_attn@8 free AGAIN (+0.010) for −1.00 GB |
| m4l6a8e8_rp12 | 2.89 | 5.50 | 0.920 | 0.070 | 12251 | 2.89 GB / 0.920 — superseded by m5l6a8e4: fewer bytes AND 3 pts more |
| m4l8a8e4_g64 | 2.89 | 5.50 | 0.790 | 0.200 | 15988 | g=64 does not help (−0.030) and costs +0.06 GB |
| m5l6a8e4_rp12 | 2.86 | 5.44 | 0.950 | 0.040 | 10838 | **BEST OVERALL** 2.86 GB / 0.950 = bf16 exactly, 2.94x, fewer tokens than bf16 |
| m5l6a8e4_rp12_checkpoint | 2.86 | 5.44 | 0.905 | 0.082 | 9968 | RTN g128: mlp5 lin6 attn8 emb4 |
| r12_balanced6000_c_checkpoint | 2.86 | 5.43 | 0.914 | 0.061 | 7509 | balanced learned source: healthy 0.914, below short2500 |
| r12_balanced6000_gauge_c_checkpoint | 2.86 | 5.43 | 0.914 | 0.041 | 7284 | gauge cuts truncation but trades conditional correctness; accuracy stays 0.914 |
| r12_hadamard_c_checkpoint | 2.86 | 5.43 | 0.887 | 0.098 | 9999 | fixed-transform codec: 0.887; rejected |
| r12_short2500_c_checkpoint | 2.86 | 5.43 | 0.916 | 0.052 | 7805 | **NEW C FRONTIER** short2500 + m5l6a8e4: n=560 0.916 |
| r12_short2500_gauge_c_checkpoint | 2.86 | 5.43 | 0.909 | 0.070 | 8323 | exact SwiGLU gauge control: 0.909 vs ordinary short C 0.916 |
| m4l8a8e4 | 2.83 | 5.38 | 0.820 | 0.190 | 14790 | acc|finished 0.988 — the 8 pt gap was all truncation |
| m4l8a8e4_rp12 | 2.83 | 5.38 | 0.900 | 0.100 | 12921 | 2.83 GB at w16 accuracy — rp=1.20 not 1.10, zero bytes |
| all4_lin8 | 2.68 | 5.10 | 0.690 | 0.340 | 18496 | embed@4 looked free here (−3 pts); round 4 revised this |
| m4l6a8e4_g64 | 2.64 | 5.02 | 0.870 | 0.130 | 15043 | linear_attn@6 at g=64 |
| m3l6a8e8_rp12 | 2.61 | 4.96 | 0.300 | 0.700 | 24906 | mlp@3, everything else healthy: **0.300** — damaged, NOT dead |
| m3l6a8e8_rp135 | 2.61 | 4.96 | 0.030 | 0.950 | 31513 | same weights at rp=1.35: 0.300 → 0.030. The penalty optimum has a ceiling |
| m4l6a8e4_rp12 | 2.57 | 4.90 | 0.840 | 0.150 | 13894 | 2.57 GB / 0.840 — embed@4 costs ~8 pts vs embed@8 here |
| m3l8a8e4 | 2.54 | 4.84 | 0.220 | 0.850 | 28558 | MLP cliff between 4 and 3 bits (RTN) |
| m4l5a8e4_rp12 | 2.45 | 4.66 | 0.860 | 0.130 | 13712 | 2.45 GB / 0.860 — GDN survives 5 bits |
| mlp3_lin8 | 2.40 | 4.56 | 0.110 | 0.940 | 31033 | mlp@3 cliff (RTN; untested with a calibrated quantizer) |
| gptq_m3l4a8e8_gar_rp12 | 2.36 | 4.48 | 0.910 | 0.070 | 11187 | **BEST GPTQ PROBE** 2.36 GB / 0.910; only 3 pts below re-measured bf16 |
| m4l4a8e4_rp12 | 2.32 | 4.42 | 0.750 | 0.270 | 17637 | 0.670 → 0.750 purely from retuning the penalty |
| m4l4a8e4 | 2.32 | 4.42 | 0.670 | 0.410 | 19976 | GDN@4 at rp=1.10 |
| m3l3a8e8_g64_rp12 | 2.30 | 4.37 | 0.000 | 0.990 | 32538 | g=64 does not rescue 3-bit either — 0.000 |
| gptq_m3l3a8e8_gar_rp12 | 2.23 | 4.24 | 0.860 | 0.120 | 12584 | **B PRECURSOR** exact RTN recipe rose 0.000→0.860; +30k vocab projects to 1.664 GB |
| m3l3a8e8_rp12 | 2.23 | 4.24 | 0.000 | 0.990 | 32446 | 0.000 — adding GDN@3 on top of mlp@3 is what actually kills it |
| all4 | 2.18 | 4.14 | 0.380 | 0.670 | 25224 | acc|finished 1.000 — the loss is pure truncation |
| mlp2_lin8 | 2.11 | 4.02 | 0.000 | 0.000 | 1023 | distinct failure: gibberish, stops at 1k tokens, 0% parse |
| m4l6a8e4_rp12_sh2 | 2.06 | 5.13 | 0.000 | 0.880 | 30264 | 2x MLP sharing, no recovery: 0.000. Even the gentle factor collapses |
| gptq_m3l4a6e4_gar_rp12 | 1.97 | 3.74 | 0.860 | 0.130 | 13965 | 1.97 GB / 0.860; +30k vocab projects to 1.678 GB but leaves only 4 MB slack |
| mlp3_lin4 | 1.89 | 3.60 | 0.050 | 0.980 | 32224 | 98% truncated, yet acc|finished still 1.000 |
| m4l6a8e4_rp12_sh4 | 1.81 | 5.32 | 0.000 | 0.460 | 28836 | 4x MLP sharing, no recovery: 0.000 at trunc 0.46 — finishes, wrong |
| r14_b_w9_checkpoint | 1.68 | 3.20 | 0.868 | 0.043 | 7592 | Round-14 physical zlib B; W3/W4/W9 body and 30k token-predictive rows; saved 147302963 bytes |
| r19_b_jsd_r14_k100t1_checkpoint | 1.68 | 3.20 | 0.887 | 0.037 | 7466 | Rank-14 top100/T1 grouped JSD; cache fidelity rescues rank14 but does not beat R18 (24 new-only vs 29 incumbent-only, p=.583132) |
| r19_b_jsd_r14_best_checkpoint | 1.68 | 3.20 | 0.863 | 0.071 | 7853 | Rank-14 top64/T2 grouped JSD; rejected despite lower training loss, paired-significant regression versus R18 (16 new-only vs 35 incumbent-only, p=.010974) |
| r19_b_jsd_r14_tail_checkpoint | 1.68 | 3.20 | 0.893 | 0.023 | 7102 | Rank-14 tail-only grouped JSD; termination improves but conditional correctness falls, statistically tied to R18 (23 new-only vs 25 incumbent-only, p=.885433) |
| r10_b2_pf36_checkpoint_rp120 | 1.68 | 3.20 | 0.787 | 0.179 | 12589 | **PHYSICAL B FRONTIER** n=560 0.787: one problem above Round 9, effectively tied |
| r10_b2_pf36_rp115 | 1.68 | 3.20 | 0.760 | 0.210 | 15339 | 36k problem-first physical B, rp=1.15 |
| r10_b2_pf36_rp120 | 1.68 | 3.20 | 0.810 | 0.180 | 13557 | **ROUND 10 GATE WINNER** 1.680 GB / 0.810; must defer to n=560 |
| r10_b2_pf36_rp125 | 1.68 | 3.20 | 0.740 | 0.140 | 13348 | lower truncation, but acc|finished collapses 0.988→0.860 |
| r22_aaac_act_qkv_out_checkpoint | 1.68 | 3.19 | 0.857 | 0.070 | 7859 | Activation-aware adaptive codebooks on GDN QKV+out; largest measured local MSE reduction at 43.27%, but accuracy significantly loses to R18 (19 vs 41, p=.006218) |
| r22_aaac_act_qkv_z_checkpoint | 1.68 | 3.19 | 0.850 | 0.043 | 7082 | Activation-aware adaptive codebooks on GDN QKV+Z only; local MSE falls 40.35% and termination is good, but conditional correctness falls and the row significantly loses to R18 (15 vs 41, p=.000686) |
| r14_b_i160e2_checkpoint | 1.67 | 3.17 | 0.855 | 0.087 | 9024 | Round-14 physical zlib B; W3/W4/W8 body, 30k output plus 160k-W2 input rows; saved 211775275 bytes |
| r22_aaac_act_full_lzma_checkpoint | 1.67 | 3.17 | 0.852 | 0.073 | 8087 | Full 72-tensor activation-aware W4 GDN adaptive-codebook artifact; LZMA makes it physically in-band and weighted MSE falls 41.31%, but accuracy significantly regresses versus R18 (13 new-only vs 38 incumbent-only, p=.000621) |
| r22_aaac_weight_full_lzma_checkpoint | 1.67 | 3.17 | 0.836 | 0.095 | 8399 | Full 72-tensor weight-MSE W4 GDN adaptive-codebook control; LZMA fits physically and MSE falls 25.36%, but it is the worst Round-22 row and significantly regresses versus R18 (13 vs 47, p=.000012) |
| b0_base_n30_rp12 | 1.66 | 3.17 | 0.833 | 0.167 | 14164 | INVALID diagnostic: original omitted rows improve 0.767→0.833 on n=30 |
| b0_mean_n30_rp12 | 1.66 | 3.17 | 0.767 | 0.233 | 15594 | submission-valid mean omitted-row fill: no gain over zero on n=30 |
| b0_zero_checkpoint_rp12 | 1.66 | 3.17 | 0.786 | 0.198 | 12918 | same physical B0 on n=560: 0.786, acc|finished 0.971 |
| b0_zero_nomask_n30_rp12 | 1.66 | 3.17 | 0.767 | 0.233 | 15364 | n=30 deployment control without an explicit output keep-set: ties zero fill |
| b0_zero_rp12 | 1.66 | 3.17 | 0.780 | 0.150 | 13539 | **PHYSICAL B CANDIDATE** 1.664 GB / 0.780; exact GPTQ codes + 30k stored rows |
| r10_b1_pf30_rp115 | 1.66 | 3.17 | 0.790 | 0.210 | 15448 | 30k problem-first physical B, rp=1.15: pure termination loss |
| r10_b1_pf30_rp120 | 1.66 | 3.17 | 0.800 | 0.180 | 14000 | 30k problem-first physical B, rp=1.20; no material gain over Round 9 |
| r10_b1_pf30_rp125 | 1.66 | 3.17 | 0.670 | 0.240 | 14565 | 30k physical B over-penalized: 0.800→0.670 |
| r20_b_r16_mlp_tailboost_checkpoint | 1.66 | 3.16 | 0.864 | 0.064 | 7529 | Rank16 MLP-only top100/T1 tailboost correction; lowest held-out JSD but paired-significant regression versus R18, disproving held-out teacher loss as a cross-architecture selector |
| r22_aaac_act_z_out_checkpoint | 1.66 | 3.16 | 0.861 | 0.064 | 7993 | Activation-aware adaptive codebooks on GDN Z+out; best AAAC row despite adapting the fewest weights, but still significantly below R18 (20 new-only vs 40 incumbent-only, p=.013489) |
| r14_b_i60e4_checkpoint | 1.66 | 3.16 | 0.866 | 0.054 | 8276 | Round-14 physical zlib B; W3/W4/W8 body, 30k output plus 60k-W4 input rows; saved 170933198 bytes |
| r19_b_jsd_r8_best_checkpoint | 1.66 | 3.15 | 0.891 | 0.041 | 7371 | Rank-8 grouped-JSD replication retaining lowest training-loss step; statistically tied to R18 final-step .896 (25 new-only vs 28 incumbent-only, p=.783846) |
| r18_b_postq_jsd_r8_checkpoint | 1.66 | 3.15 | 0.896 | 0.041 | 7258 | Round-18 provisional B frontier; physically charged grouped-JSD rank-8 correction after quantization, 33 new-only vs 23 old-only (p=.228806) |
| r23_b_r18_jsd_checkpoint | 1.66 | 3.15 | 0.871 | 0.055 | 7705 | Round-23 matched 20% precommit winner; +.021 over R13, paired 33/21 (p=.133674); holdout .444 vs .460 |
| r18_b_postq_hard_r8_checkpoint | 1.66 | 3.15 | 0.850 | 0.061 | 8057 | Round-18 charged rank-8 post-quantization hard-CE control; significantly regresses versus R13 .879 (p=.044047) |
| r18_b_postq_mixed_r8_checkpoint | 1.66 | 3.15 | 0.887 | 0.055 | 7672 | Round-18 charged rank-8 post-quantization 50/50 hard-CE and forward-KL adapter; small provisional gain over R13 |
| r18_b_postq_kl_r8_checkpoint | 1.66 | 3.15 | 0.879 | 0.050 | 7508 | Round-18 charged rank-8 post-quantization forward-KL adapter; exactly ties R13 accuracy with 23/23 paired flips |
| r20_b_r8_k100_tailboost_checkpoint | 1.66 | 3.15 | 0.873 | 0.054 | 7421 | Rank8 top100/T1 uniform-plus-tail JSD; no factorial or frontier gain, 17 new-only vs 30 R18-only (p=.078941) |
| r20_b_r8_k100_uniform_checkpoint | 1.66 | 3.15 | 0.868 | 0.055 | 7499 | Rank8 top100/T1 uniform JSD; higher teacher mass does not improve accuracy and significantly loses to R18 (19 new-only vs 35 incumbent-only, p=.040224) |
| r20_b_r8_k64_tailboost_checkpoint | 1.66 | 3.15 | 0.864 | 0.048 | 7413 | Rank8 top64/T2 uniform-plus-tail JSD; rejected, paired-significant regression versus R18 (13 new-only vs 31 incumbent-only, p=.009560) |
| r20_b_r8_k64_uniform_checkpoint | 1.66 | 3.15 | 0.886 | 0.045 | 7345 | Best Round-20 row; rank8 top64/T2 uniform JSD selected on 32 held-out traces, below R18 .896 but statistically tied (23 new-only vs 29 incumbent-only, p=.488456) |
| r29_b_astc20_checkpoint_a | 1.65 | 3.14 | 0.857 | 0.077 | 8387 | Round-29 selective ASTC-20 replicate A; 15 modified MLP tensors, pooled .8625 below R13 .864286 |
| r29_b_astc20_checkpoint_b | 1.65 | 3.14 | 0.868 | 0.055 | 7860 | Round-29 selective ASTC-20 replicate B; candidate-only winner but not project frontier |
| r20_b_r16_attn_tailboost_checkpoint | 1.65 | 3.14 | 0.880 | 0.039 | 7097 | Rank16 attention/GDN-only top100/T1 tailboost correction; best structural row and best termination, but below R18 .896 and statistically tied (22 new-only vs 31 incumbent-only, p=.271679) |
| all3_rp13 | 1.65 | 3.14 | 0.000 | 1.000 | 32768 | rp=1.30 made truncation WORSE (1.000) — past the useful range |
| all3_rp14 | 1.65 | 3.14 | 0.000 | 0.900 | 29835 | trunc 0.900, still 0.000 — finishing more does not mean answering |
| all3_rp15 | 1.65 | 3.14 | 0.000 | 0.660 | 24786 | trunc 0.660 and tokens −23%, accuracy STILL 0.000. Law 1 breaks here |
| all3 | 1.65 | 3.14 | 0.000 | 0.980 | 32120 | collapsed — this is the RTN row of the published recovery ladder |
| r15_b_qadapt_uniform_checkpoint | 1.63 | 3.10 | 0.841 | 0.109 | 8940 | Round-15 physical B; uniform hard-target adaptation from restored frontier, then seed-1505 re-GPTQ |
| r16_b_adapt_uniform_seed0_checkpoint | 1.63 | 3.10 | 0.841 | 0.093 | 8646 | Round-16 adapted B after seed-0 re-GPTQ; paired-significant regression versus its BF16 pre-GPTQ diagnostic |
| r15_b_qadapt_boundary_checkpoint | 1.63 | 3.10 | 0.838 | 0.093 | 8547 | Round-15 physical B; first and final 512 completion tokens weighted 2x; best termination among failed recovery arms |
| r15_b_qadapt_early_checkpoint | 1.63 | 3.10 | 0.832 | 0.114 | 8961 | Round-15 physical B; first 512 completion tokens weighted 2x during hard-target adaptation |
| r15_b_qadapt_tail_checkpoint | 1.63 | 3.10 | 0.841 | 0.120 | 9392 | Round-15 physical B; final 512 completion tokens weighted 2x during hard-target adaptation |
| r23_b_r13_base_checkpoint | 1.63 | 3.09 | 0.850 | 0.068 | 7990 | Round-23 matched adapter-free B fallback; gate .910 and holdout .460, but checkpoint loses to R18 JSD |
| r22_sr_all_g20_s2201_checkpoint | 1.63 | 3.09 | 0.884 | 0.061 | 7914 | Unbiased stochastic projection of 2x R18 correction; 6.581M absolute code steps and best conditional correctness in Round 22, but total accuracy remains below and tied to R18 (22 vs 29, p=.401062) |
| r22_sr_all_g10_s2201_checkpoint | 1.63 | 3.09 | 0.871 | 0.064 | 7790 | Unbiased stochastic projection of the exact 1x R18 correction with seed 2201; 3.291M code changes but no gain over deterministic projection or the R18 frontier (21 vs 35, p=.081427) |
| r22_sr_all_g10_s2202_checkpoint | 1.63 | 3.09 | 0.891 | 0.046 | 7351 | Best Round-22 row: same gain-1 stochastic projection as seed2201 but independent seed2202; .891 is tied to R18 (22 new-only vs 25 incumbent-only, p=.770867), while the 2-point seed spread shows representation lottery rather than a robust improvement |
| r22_sr_all_g05_s2201_checkpoint | 1.63 | 3.09 | 0.873 | 0.061 | 7864 | Seeded unbiased stochastic projection of 0.5x R18 correction; changes 1.646M/3.565B codes and is statistically tied to but below R18 (24 new-only vs 37 incumbent-only, p=.123731) |
| r13_b_m3l4a8_body_checkpoint | 1.63 | 3.09 | 0.879 | 0.037 | 7533 | Round-13 Bucket-B frontier; physical zlib artifact saved 164461394 bytes |
| r28_b_r13_checkpoint_a | 1.63 | 3.09 | 0.882 | 0.048 | 7653 | Round-28 matched R13 control replicate A; first half of authoritative repeated control |
| r28_b_r13_checkpoint_b | 1.63 | 3.09 | 0.861 | 0.052 | 7568 | Round-28 matched R13 control replicate B; pooled R13 accuracy across repeats is .871429 |
| r29_b_r13_checkpoint_a | 1.63 | 3.09 | 0.863 | 0.057 | 7847 | Round-29 matched R13 control replicate A; pooled R13 accuracy across repeats is .864286 |
| r29_b_r13_checkpoint_b | 1.63 | 3.09 | 0.866 | 0.055 | 7965 | Round-29 matched R13 control replicate B; pooled 968/1120 beats ASTC-20 966/1120 |
| r16_b_base_seed1505_checkpoint | 1.63 | 3.09 | 0.870 | 0.052 | 7824 | Round-16 unchanged rebuilt B source, GPTQ seed 1505; seed change is not the Round-15 regression cause |
| r21_grid_all_a10_checkpoint | 1.63 | 3.09 | 0.870 | 0.050 | 7769 | Frozen-grid projection of the exact 1x Round-18 correction; 5,789/3.565B codes changed, all in full attention; below R18 (18 new-only vs 33 incumbent-only, p=.048874) |
| r21_grid_attention_a20_checkpoint | 1.63 | 3.09 | 0.857 | 0.062 | 7931 | Frozen-grid 2x attention/GDN projection; GDN changes zero codes so the 132,051 changes are all full attention; significantly below R18 (17 new-only vs 39 incumbent-only, p=.004562) |
| r21_grid_all_a20_checkpoint | 1.63 | 3.09 | 0.870 | 0.052 | 7719 | Frozen-grid projection of 2x Round-18 correction; 132,051/3.565B codes changed, all in full attention; below R18 with borderline paired direction (21 new-only vs 36 incumbent-only, p=.062737) |
| r21_grid_all_a40_checkpoint | 1.63 | 3.09 | 0.863 | 0.061 | 7772 | Frozen-grid projection of 4x Round-18 correction; 2.114M changes remain almost entirely full-attention codes and accuracy significantly regresses (17 new-only vs 36 incumbent-only, p=.012660) |
| r21_grid_all_a05_checkpoint | 1.63 | 3.09 | 0.857 | 0.059 | 7917 | Frozen-grid projection of 0.5x Round-18 correction; only 230/3.565B codes changed, all in full attention; significantly below R18 (14 new-only vs 36 incumbent-only, p=.002602) |
| r21_grid_gdn_a20_checkpoint | 1.63 | 3.09 | 0.843 | 0.079 | 8458 | Exact no-change control: 2x GDN projection changed 0/1.007B codes. Its .843 versus historical R13 .879 exposes material generation-run variance; significantly below R18 (20 new-only vs 50 incumbent-only, p=.000440) |
| r16_b_base_seed0_checkpoint | 1.63 | 3.09 | 0.857 | 0.064 | 8185 | Round-16 unchanged rebuilt B source, GPTQ seed 0; did not reproduce retained Round-13 frontier |
| r28_b_global_fourier_conf_checkpoint_a | 1.63 | 3.09 | 0.864 | 0.050 | 7634 | Round-28 confidence-Fourier replicate A; selected step zero, zero changed physical codes |
| r28_b_global_fourier_conf_checkpoint_b | 1.63 | 3.09 | 0.873 | 0.064 | 8017 | Round-28 confidence-Fourier replicate B; pooled .868750 loses to repeated R13 .871429 |
| r28_b_global_fourier_checkpoint_a | 1.63 | 3.09 | 0.857 | 0.070 | 8199 | Round-28 global Fourier replicate A; selected step zero, zero changed physical codes |
| r28_b_global_fourier_checkpoint_b | 1.63 | 3.09 | 0.863 | 0.057 | 7832 | Round-28 global Fourier replicate B; pooled .859821 loses to repeated R13 .871429 |
| r13_b_m3l3a8_i100_checkpoint | 1.60 | 3.05 | 0.845 | 0.113 | 9856 | 100k input W3 asymmetric-vocab control |
| r29_b_width7296_checkpoint_a | 1.59 | 3.03 | 0.825 | 0.123 | 10255 | Round-29 coupled 7296-wide SwiGLU subnet replicate A; coherent but pooled .819643 |
| r29_b_width7296_checkpoint_b | 1.59 | 3.03 | 0.814 | 0.120 | 10044 | Round-29 coupled 7296-wide SwiGLU subnet replicate B; loses 50/1120 to R13 but earns behavioral-distillation follow-up |
| r13_b_m3l3a8_i60_checkpoint | 1.57 | 2.99 | 0.823 | 0.118 | 9754 | 60k input W4 asymmetric-vocab control |
| r13_b_m3l4a6_body_checkpoint | 1.53 | 2.90 | 0.825 | 0.129 | 10083 | W3/W4/W6 body-balance control |
| r14_gsq_2bit_n12 | 1.04 | 1.97 | 0.000 | 0.667 | 22523 | Round-14 learned GSQ four-level control; outside A by 195007552 bytes; 200 packed tensors |
| r11_a_ternary_uniform_n12 | 0.84 | 1.84 | 0.000 | 0.833 | 29510 | Lowest weight error in Round 11; zero parse; omitted input rows remained uncharged |
| r11_a_ternary_protect_attn_n12 | 0.84 | 1.83 | 0.000 | 1.000 | 32768 | Ternary with protected attention; zero parse; omitted input rows remained uncharged |
| r11_a_sparse4_mlp_n12 | 0.84 | 1.83 | 0.000 | 1.000 | 32768 | Four sparse MLP residuals per group did not rescue the cold start |
| r13_a_srr8_n12 | 0.83 | 1.58 | 0.000 | 1.000 | 32768 | Rank-8 structured residual slightly lowered weight error but failed generation |
| r14_gsq_ternary_n12 | 0.83 | 1.58 | 0.000 | 1.000 | 32768 | Round-14 in-band learned GSQ ternary; 200 packed tensors |
| r13_a_srr4_n12 | 0.82 | 1.56 | 0.000 | 1.000 | 32768 | Rank-4 structured residual slightly lowered weight error but failed generation |
| r11_a_vq15_sparse_gdn_n12 | 0.81 | 1.78 | 0.000 | 0.833 | 27437 | VQ MLP plus sparse GDN; no parseable output |
| r11_a_ternary_mlp_binary_gdn_n12 | 0.81 | 1.78 | 0.000 | 1.000 | 32768 | Scalar base selected for a charged rank-8 Round-12 recovery adapter |
| r13_a_activation_weighting_n12 | 0.81 | 1.55 | 0.000 | 1.000 | 32768 | Original and short-source activation-weighted ternary controls both failed |
| r13_a_sigma_n12 | 0.81 | 1.55 | 0.000 | 0.667 | 26761 | Activation-ordered sigma-delta failed coherence and worsened weight error |
| r11_a_sparse2_protect_attn_n12 | 0.81 | 1.77 | 0.000 | 1.000 | 32768 | Binary plus two exact residuals per group; cold start collapsed |
| r11_a_vq15_uniform_n12 | 0.76 | 1.66 | 0.000 | 0.083 | 2733 | Finished 11/12 yet parsed 0/12; strongest evidence A failure is reasoning, not termination |
| r11_a_vq15_protect_attn_n12 | 0.75 | 1.65 | 0.000 | 1.000 | 32768 | Protected-attention VQ allocation; zero parse and full truncation |
| r11_a_vq1_mlp_protect_gdn_n12 | 0.75 | 1.65 | 0.000 | 0.417 | 13897 | Finished 7/12; selected as a distinct rank-16 Round-12 recovery base |
| r14_gsq_binary_n12 | 0.59 | 1.12 | 0.000 | 1.000 | 32768 | Round-14 in-band learned GSQ binary; 200 packed tensors |
| r11_a_vq1_uniform_n12 | 0.53 | 1.17 | 0.000 | 1.000 | 32768 | One-bit additive VQ control; largest A margin but complete cold-start collapse |
| r11_control_gptq_body2_n12 | — | — | 0.000 | 0.917 | 32419 | Calibrated GPTQ full-body@2 cold-start control; not a Bucket-A artifact |
| r11_control_gptq_mlp2_n12 | — | — | 0.000 | 0.917 | 30943 | Calibrated GPTQ MLP@2 cold-start control; not a Bucket-A artifact |
| r12_short2500_b_token_checkpoint | — | — | 0.834 | 0.082 | 8501 | **NEW B FRONTIER** token predictor: n=560 0.834 vs zero 0.814 |
| r12_short2500_b_zero_checkpoint | — | — | 0.814 | 0.111 | 9374 | short-source physical B zero fill: n=560 0.814 |

Baseline: **bf16 = 0.940 acc, 0.060 trunc, 10491 tokens, 8.41 GB** (`bf16_rp120`, greedy + repetition_penalty=1.20 — bf16's actual optimum).
