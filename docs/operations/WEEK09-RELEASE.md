# Final checkpoint: Week09 release status, 23 November 2026

The live public weekly evaluator at `31e1a8d` accepts Week09 (both
target fixtures); its validator rejected Final. The public TA *midterm*
fetcher at `0a7f184` rejects both Final and Week09 and accepts Week07.
These are different tools. The final instructions permit WeekNN and a
previously submitted model. The hidden final is not a public sample test.

- Both selected R44/R52 HF weight files were uploaded to public Week09
  Submission01 repositories under `safffrron`. The anonymous Hub file
  metadata matches the SHA-256 identifiers in [the selections](../FINAL.md).
- The 20% Week09 code is in the private CS6013 repo, commit `a01eb37`.
  The instructor and TA accounts are collaborators. The user authorized
  sharing the four reviewed training/calibration inputs in this repo.
- No Week09 10% code release was made. The exact selected weights and
  working decoder survive. The original upstream A training splits have
  not been located; do not describe existing learned weights as a complete
  from-original-base compressor.
- The earlier Week08 10% pair is an allowed fallback and its historical
  Pandu receipt says PASS_OFFICIAL_RUNTIME. Do not combine that GitHub
  folder with the Week09 weights. No final form submission was made here.

Pandu Week09 20% check: `.work/week09-verification/compression20-dyho2t2w/`.
Use its actual `receipt.json` for verification status. The runner uses an
isolated checkout of the unchanged course eval.sh and selects the cu129
vLLM wheel as during previous verifications. The published B pair passed:
`status=ok`, 2/2 parsed, 2/2 correct on the two public samples, size fraction
0.191317. This is not a hidden-test score. A local copy of the receipt is
in `.work/final-release/results/Compression_20/week09-official-receipt.json`.
