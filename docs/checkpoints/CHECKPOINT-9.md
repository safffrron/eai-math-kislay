# Checkpoint 9 — Round 25 known-tree exhaustion and direct code QAT

Date: 22 August 2026

Scope: final bounded audit of the maintained experiment forests plus the first
sequence-trained, physically serialized GPTQ code maps

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 25 completed all 45 resumable stages in 18 hours 08 minutes. It screened
14 remaining cross-domain premises on a shared real-Qwen cache, trained four
physical direct-code candidates, froze selection at n=100, and evaluated the
winner and R18 incumbent over the same 560-problem checkpoint. No submission
frontier moved.

The selected GDN-only code map scores `.910` at n=100 but only `.861` at n=560.
The same-invocation R18 control scores `.889`. Because the pasted evidence does
not include paired per-problem flips, the 2.8-point difference is descriptive;
no paired-significance claim is made. It is nevertheless decisively negative
for model selection: the challenger neither improves the point estimate nor
offers a simpler artifact than the retained R13/R18 choices.

| model | physical bytes | n | accuracy | parse | truncation | mean tokens | acc when finished |
|---|---:|---:|---:|---:|---:|---:|---:|
| R18 grouped-JSD incumbent | 1,657,231,034 charged historically | 560 | **.889** | .971 | .048 | 7,594 | .931 |
| GDN rank8 direct codes | 1,626,488,268 | 560 | .861 | .936 | .080 | 8,717 | **.936** |

The challenger is not worse at solving problems once it finishes: conditional
accuracy rises slightly, `.931→.936`. The loss comes from termination and
parse behavior: truncation rises 3.2 points, parse falls 3.5 points, and mean
generation grows by 1,123 tokens. The familiar approximation explains nearly
the complete score: `(1-.080)×.936 ≈ .861`. Direct GDN code changes damaged
long-horizon generation stability rather than local mathematical competence.

## Direct realized-code experiment

All four artifacts remain in Bucket B with 55.9 MB of conservative margin.

| arm | changed codes | changed fraction | held-out JSD | n=30 | n=100 | verdict |
|---|---:|---:|---:|---:|---:|---|
| all, rank2, radius1, uniform | 2,680 | .000082% | .024726 | .767 | .900 | effectively a no-change endpoint |
| attention/GDN, rank4, radius1, uniform | 1,439,283 | .142980% | .021278 | .900 | .890 | code mobility works, no gate gain |
| GDN, rank8, radius1, tail | 1,147,362 | .113980% | **.018525** | .900 | **.910** | selected; checkpoint `.861` |
| all, rank4, radius2, tail | 11,819 | .000361% | .024912 | .900 | .860 | larger radius does not overcome gradient dilution |

This establishes three mechanism-level facts:

1. The direct physical path works. Training, hard rounding, packing, restore,
   and generation use the same realized integer map; there is no adapter or
   post-training projection gap.
2. Scope determines whether codes move. Restricted attention/GDN objectives
   cross roughly one million thresholds, while both all-body proposals change
   almost nothing despite equal sequence training. Low-rank updates distributed
   across the whole body suffer severe gradient dilution.
3. Teacher JSD and n=100 agree on the GDN arm but do not generalize to n=560.
   Selecting the maximum of four noisy n=100 scores also creates winner's
   curse: GDN leads the nearest direct-code arm by one problem and merely ties
   the R13 gate control. That is not a robust frontier.

The failed result closes the tested low-rank STE proposal—not the concept of
training submitted codes. Reopening direct discrete training requires a
changed optimizer/parameterization and a validation signal tied to long-chain
termination, not another rank, radius, seed, or tail multiplier.

## Remaining-tree screens

Twelve of fourteen premises fail their frozen gates.

| family | decisive result | verdict |
|---|---:|---|
| learned hyperprior | candidate NMSE `.1443` vs W4 baseline `.00865`; MSE 16.7× worse | closed |
| six-bit scale DPCM | only `0.185%` MSE change; candidate cosine `.97598` | closed as tested |
| balanced GDN pruning | NMSE `.0451` vs required `<.02` | closed |
| KLT recurrence rotation | MSE worsens `5.74%`; NMSE `.3883` | closed |
| OPQ | MSE worsens `10.68%`; NMSE `.4942` | closed |
| tensor-train embedding | best NMSE `.4919` | closed |
| depth Haar | eight planes retain only `34.94%`, not `90%` | closed |
| MPO rank proxy | 44.47% relative gain but absolute NMSE `.1498` | closed |
| LittleBit/ITQ | 14.95% gain vs required 25%; NMSE `.6126` | closed |
| SwiGLU THC | NMSE `.0770` vs required `.05` | closed |
| shared tile dictionary | mean NMSE `.6700` | closed |
| learned two-bit control | MSE worsens `250.38%`; NMSE `1.2062` | closed |

Two relative-error gates pass:

- learned butterfly lowers two-bit activation MSE by `39.43%`, but its
  absolute NMSE remains `.2112` and output cosine `.8901`;
- binary plus succinct sparse residual lowers MSE by `61.18%`, but absolute
  NMSE remains `.1177` and cosine `.9408`.

These are credible changed premises, not model candidates. Their relative
gains justify exactly one promotion each; their absolute errors forbid claims
that A is solved. Before entering entirely new territory, each needs a
physically charged whole-model funnel with a strict early coherence stop.

## Frozen frontier after Round 25

| bucket | frontier | conclusion |
|---|---:|---|
| A / 10% | no correct candidate | twelve final premises closed; butterfly and sparse-residual promotion remain |
| B / 20% | R18 `.896` historical / `.889` same-run | retain R18; direct low-rank code-QAT `.861` is rejected |
| C / 40% | R18 `.946` observed / block64 `.93` robust | unchanged and frozen |

The machine-readable record is
`experiments/rounds/r25_trajectory_code_qat/archived-summary.json`.

## Next action

Run one bounded physical promotion for butterfly and one for succinct sparse
residuals. If both fail their early generation gates, the maintained known
trees are empirically exhausted under the project's definition and the next
round must introduce a genuinely new global representation rather than revive
a closed family.
