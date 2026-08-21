# Round 25 — trajectory-trained physical code maps

Round 24 closed seven training-free changed-representation branches. Round 25
tests the remaining changed premise: optimize the integer codes that will
actually be submitted, inside the sequence-level teacher forward pass.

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

The four arms separate breadth and depth:

1. all major GPTQ linears, rank 2, radius 1, uniform positions;
2. attention and GDN linears, rank 4, radius 1, uniform positions;
3. GDN linears, rank 8, radius 1, completion-tail emphasis;
4. all major linears, rank 4, radius 2, completion-tail emphasis.

Every arm uses the same short2500 top-k teacher cache, held-out selection and
physical validation. An n=30 signal prevents a broken artifact from consuming
a gate. All surviving arms receive n=100; the frozen winner receives n=560
alongside the R18 incumbent in the same invocation.
