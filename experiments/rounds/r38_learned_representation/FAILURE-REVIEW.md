# R38 response-level follow-up — 10 September 2026

Source: user-supplied `failure-examples.json`,551,050 bytes, SHA256
`446797334a59abbe12cd401123712036967c4ce1b18065071cb9a84ee7a950b8`.
The file supplies20 run taxonomies and126 selected head/tail excerpts. The
collector takes the first up to three wrong examples per category; these are
**not random samples, full trajectories, or teacher repair attempts**. We
inspected representative concrete cases and checked the complete count tables.
[Reviewed counts](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r38_learned_representation/reviewed-failures.json) preserve all taxonomies and excerpt
IDs. Original full generation files remain on Pandu. This follow-up qualifies,
but does not overwrite, the [frozen R38 verifier scores](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r38_learned_representation/reviewed-evidence.json).

## 1. Exact failure counts replace the earlier bounds

| Run | Correct / n | Wrong, budget exhausted | Finished, scorer-wrong | Finished, unparsed | Correct despite truncation |
|---|---:|---:|---:|---:|---:|
| Direct A audit |29/300|247|23|1|5|
| Direct A gate |13/100|83|4|0|2|
| R34 audit3810 |120/300|127|52|1|1|
| R34 audit3820 |117/300|134|48|1|3|
| x_gdn audit3810 |138/300|69|92|1|4|
| x_gdn audit3820 |135/300|82|82|1|1|

Direct A has247/271=**91.14%** of verifier errors associated with truncation.
It finishes48 audit responses,24 verifier-correct: finished-only accuracy is
**50%**, not29/48. Five correct predictions appear in unfinished responses.
The file now resolves the overlap that the aggregate table could not.

Across the two B audit seeds, x_gdn reduces wrong-truncated response rows
261→151 while finished scorer-errors rise102→176. Overall verifier errors
fall363→327. These are response-seed rows on300 shared questions, not600
independent problems and not paired transition counts. We cannot infer that
the same110 avoided truncations became74 wrong and36 correct without full IDs.
Finished-only accuracy is about69–70% for R34 and59–62% for x_gdn; completing
more difficult responses changes the conditioning set. This does not reverse
the higher overall verifier accuracy of x_gdn.

## 2. Genuine reasoning failures: preserving constraints matters

### A loses elementary algebra and the meaning of constraints

- `a_direct_audit / omni2:1465`: the stated update is `a[i+1]=2*a[i]+1`.
  The final solution replaces it with `a[i]=a[0]+i`, chooses2013 and claims
  a one-step arrival at2014. Direct substitution gives4027, not2014. This
  finished answer is genuinely wrong, not an extractor issue.
- `a_direct_audit / omni2:122`: proposes `f(n)=cn+d` with arbitrary `d`
  for an additivity constraint. Substitution yields one `d` on the left and
  two on the right, forcing `d=0`. The final answer fails its own simple test.
- `a_direct_audit / omni2:103`: the late text considers choosing integer
  `k_i=a_i` for arbitrary real `a_i`, then alternates existential minimization
  with a maximum over all integer choices. It is losing both domain and
  quantifier structure, not just needing more time to finish a valid proof.
- `a_direct_audit / omni2:1`: eventually treats `m` as the number of matrix
  entries and reasons toward `n^2`, whereas `m` bounds record maxima per
  row/column. This is semantic drift through a long self-correction cycle.
- Cold A's24 failures are all unparsed; the sample includes two-token `?`
  responses and long incoherent text. Its zero truncation never meant health.

The examples support real learning-induced partial recovery from incoherence,
but they do not localize the damage to a specific layer or prove a GDN
mechanism. More output tokens alone will not fix an altered problem.

### B can do the arithmetic correctly for the wrong object

`x_gdn_main_ta / aime25:1` asks for polygon **AFNBCEM**. The response restates
and computes **AFBNCEM**, swapping N and B. With coordinates
A=(0,0), B=(28,0), C=(0,91), D=(4,0), E=(20,0), F=(0,13), G=(0,65),
M=(-4,26), N=(40,-65), the shoelace sums are:

- DEGF:1248, fixing the scale from its stated area288;
- requested AFNBCEM:2548, area `288*2548/1248 = 588`;
- substituted AFBNCEM:156, area `288*156/1248 = 36`.

Thus36 is exactly the model's answer for the **wrong vertex ordering**, and588
matches the reference for the requested one. The Qwen-policy excerpt also
answers36 with that wrong path. This is direct evidence of a constraint/
entity-order preservation failure, not a speculative generic hallucination.

`x_gdn_main_ta / aime25:28` similarly invents several quadrilateral names,
then dismisses the given BC=38 as a possible typo for28. HMMT19 replaces the
merging-snake process with invented terminology and eventually guesses15.
These excerpts motivate testing whether the student preserves problem facts
and checks its final construction against the original givens. They do not
justify training on these exposed evaluation questions.

## 3. The grader and data also create false failures

### Confirmed answer-representation mismatches

- `a_direct_audit / omni2:1625`: response supplies both expected pickups
  `sum(P_i)` and probability `1-product(1-P_i)` in separate boxes, matching
  the reference formulas. The collector stores only the latter as prediction.
  `answers.py::extract_boxed` explicitly returns the **last** box. The
  probability formula inherits the reference's independence assumption; this
  is a multi-part extraction mismatch, not evidence of wrong computation.
- `r34_audit_s3810` and `x_gdn_audit_s3810 / omni2:153`: both answer **Yes**
  and exhibit a positive-integer construction. The reference is **A positive
  integral solution exists.** Their final truth values agree, but both are
  labelled finished-wrong.
- `student_rollouts / deepmath:11383`: answer `z_k=-W_k(-1), k in Z` matches
  the reference `z=-W_k(-1)`. Writing `w=-z` gives `w*exp(w)=-1` directly.
  The branch-index notation and explanatory text should not make this a
  mathematical failure, even though intermediate prose has imperfections.
- `student_rollouts / deepmath:11410`: the model proves `T cross B=-N` and
  boxes **True** to answer a verification question; gold repeats the identity.
  Again, the reported wrong label is an answer-form mismatch.
- `x_gdn_main_qwen / math500:108,382`: the final strings contain literal
  **U+0008 followed by `oxed`**, not the characters `\\boxed`. They visibly
  give2 and20000/pi respectively, matching gold, but extraction returns None.
  The bad byte is present in the attached JSON; full generation/token IDs
  would be needed to locate whether it arose in model output or a later path.
  Do not silently normalize historical predictions without an audited version.
- `x_gdn_audit_s3810 / omni2:3950`: the ending states2/sqrt(5), matching
  gold, without the recognized box/fallback pattern. The proof is heuristic,
  so this is an answer-extraction observation, not certification of its proof.

### A valid alternative construction rejected by exact-reference matching

`r34_audit_s3810 / omni2:138` gives coefficients(0,1,2,1,0,1) rather than
gold(0,2,2,1,0,2). The problem asks for **a** fixed integer tuple, not a unique
tuple. Its alternative is valid on the stated nonnegative rational domain.

Our independent algebra check: put alpha=cuberoot(2),
`F(R)=(R+2)/(R^2+1)`. Then

`F(R)-alpha = (R-alpha)*(1-alpha^2-alpha*R)/(R^2+1)`.

For R>=0, the absolute multiplier is
`(alpha*R+alpha^2-1)/(R^2+1)`, strictly less than1 because
`R^2-alpha*R+2-alpha^2` has discriminant `5*alpha^2-8<0` and positive
leading coefficient. The exact inequality follows from
`alpha^2 = cuberoot(4) < 8/5` since4<512/125. R is rational and alpha is
irrational, so R-alpha is nonzero and strict contraction follows. The response
overstates strictness at alpha when saying all real R, but its submitted tuple
does satisfy the actual domain. Different coefficients are not a valid reason
to mark this construction wrong.

### Malformed/ambiguous questions require separate review

`omni2:100` contains a pairwise-differences question followed by an unrelated
20-subset packing problem, both using n. Gold `2,3,4` corresponds to the first
part, while the second asks for a minimum n with sets taking five elements
from{7,...,n}, necessarily n>=11. Both A and B visibly struggle with the
combined statement. This is a defect in the **reported question**, not a
clean reasoning test. Check the frozen source row and actual prompt IDs before
assigning the defect to upstream data or our preparation path.

`omni2:107` has malformed denominator brackets/summation structure. Both B
models interpret it as a mixed norm divided by a flattened r-norm and answer1;
the reference suggests a different intended mixed-norm denominator. Flag for
source adjudication, not automatic correctness reversal.

## 4. How this changes the R38 conclusions

The previous statement that247 A errors are budget-exhausted remains exact
under the frozen scorer. But **finished-wrong is not the same as mathematically
wrong**, and even exhausted responses may be trapped by malformed statements.
No population prevalence can be estimated from first-three error excerpts.
Do not add the known false negatives to headline accuracy and call it a new
compression frontier, nor claim the observed B gap is erased. R34 and x_gdn
both have grading errors; their corrected paired gap is currently unknown.

The same answer verifier drives source-solution acceptance and B repair pairing.
DeepMath examples show that some negatives are already correct mathematics,
and some correct teacher completions could also be rejected. Therefore the
36-pair repair yield is partly an **unresolved verification/acquisition problem**,
not solely teacher incapacity. The supplied file does not contain teacher
attempts, so the size of that contribution cannot yet be calculated.

Earned next actions, before a new expensive round:

1. Version a scorer/data audit against **all fixed responses for all controls**;
   preserve the original metrics. Add prompt-specific multi-part, yes/no and
   construction checks with negative controls, not permissive matching that
   accepts any expression seen in a chain. Do not silently change TA-facing
   grading or assume the TA uses our answer checker.
2. Blindly adjudicate malformed questions by prompt quality, applying the same
   exclusions to every model. Exposed audit questions are now diagnostic data,
   not fresh training material or a future sealed test.
3. Test constraint-preserving/completion-aware learning on a disjoint source
   population: preserve entity ordering, domain and quantifiers, and check
   candidate answers by substitution before accepting teacher repair labels.
   Keep the next experiment focused on this changed signal rather than another
   generic short-prefix loss sweep. These are hypotheses, not invented results.
4. For B repair, produce per-cut full/continuation success and verifier-rejection
   breakdowns before multiplying the rollout count. Do not alter the frozen
   R38 minimum or retroactively call its untrained arms successful.

No training, scoring implementation, checkpoint cleanup or submission was changed
in this inspection. [Candidate shortlist](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/docs/planning/CANDIDATE-SHORTLIST.md)
keeps research reserves and possible trial submissions separate.
