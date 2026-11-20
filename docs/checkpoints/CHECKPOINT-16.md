# Checkpoint 16 — Round 35 closes paired-state reconstruction

Status: **R35 complete; no frontier change; R34 retained.**

Round 35 evaluated all nine legal Bucket-B challengers. The exact R34 replay
was 507/560, so the comparison is not confounded by the earlier nondeterministic
runtime. AutoRound-200 reached 510/560, but scored 260/280 versus R34's 261/280
on frozen confirmation and 30/60 versus 34/60 on the 65k hard diagnostic. The
three-point reused-set maximum is therefore selection noise, not a promotion.

The paired-state hypothesis failed more decisively. `paired_r16` lost 21 net
questions (p=.00646) and `tail_r16` lost 25 (p=.00102). Those fits changed more
than 3.16 billion restored weights from only 1,920 training positions. Their
linear held-out objective was not a trustworthy behavioral objective. The guard
did not rescue this because only nine of 384 student rollouts were wrong; it
was never a powered test of failure-conditioned correction.

R34 is nevertheless a robust improvement over R13: +14/560 on the checkpoint,
+8/280 on project-disjoint confirmation, and +5/60 on the termination suite.
The individual paired p-values are .06491, .11532 and .26685, so this is
directionally replicated evidence rather than a claim of independent
statistical significance. On the checkpoint, most of the gain is termination:
truncation falls from 29 to 16 while accuracy conditional on finishing moves
only from roughly 92.8% to 93.2%.

## What the benchmark is measuring

MATH-500 contributes 500 of 560 rows and R34 already solves 475 (95%). AIME25
and HMMT-Feb25 are only 32/60 (53.3%). The 90.5% aggregate is therefore
partially saturated and badly imbalanced, but the model is not saturated. Of
53 checkpoint failures, 16 truncate and 37 finish with a wrong answer. Future
rounds must separately report loop/truncation, parse failure and finished-wrong
reasoning, and must add contemporary hard problems without using them for
selection.

## Architecture consequence

The repository's existing Qwen3.5 audit is sufficient: 32 decoder layers use a
3:1 pattern of 24 Gated DeltaNet recurrent blocks and 8 full-attention blocks;
every layer also has a SwiGLU MLP. The new conclusion is operational. R35's
full-sequence and cached paths differed enough that capture fell back to full
sequence, and independent corrections to 168 linear maps ignore the coupled
GDN recurrent state. Round 36 therefore performs zero-overhead architecture
grafts between R34 and AutoRound-200 before considering another learned
residual. It also measures the TA-confirmed temperature-1/32k policy directly.

Full figures and causal decisions are preserved in the
[Round-35 archive](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r35_paired_state_frontier/archived-summary.json).
