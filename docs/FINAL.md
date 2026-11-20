# Track 1 final selections — 20 November 2026

Local research evidence, not an official final result. The target is HMMT-level accuracy. The three development draws reuse the same 63 questions; they are not 189 independent problems.

| Candidate | HMMT dev: three seeds, each /63 | November /30 | Transfer /128 | Fresh /128 |
|---|---|---:|---:|---:|
| A: R44 offline JSD, phase 2 (selected) | 1, 1, 2 | 0 | 17 | 13 |
| A: R52 AQLM-best / Water-drift (each) | 0, 0, 0 | 0 | 0 | 0 |
| B: R49 QTIP-out4 parent | 29, 34, 30 | 13 | 37 | 38 |
| B: R51 sparse32 | 31, 30, 32 | 15 | 38 | 39 |
| B: R52 anchored deletion at step 128 (selected) | 34, 30, 30 | 18 | 34 | 34 |
| B: R52 last-four-block output KL at step 128 | 31, 27, 29 | 15 | 40 | 41 |

A remains weak: the two new A finalists did not solve a single confirmation item, whereas the incumbent still solved some transfer questions. B is a **contest-focused choice**, not a universal improvement. It gains five net correct over its parent on November HMMT, but gains only one across the three development draws and loses on both transfer panels. The 30-question panel is too small to guarantee an improvement on unseen finals.

| Target | Full selected package bytes on Pandu | Conservative ceiling | Independent identifier (SHA-256 of model.safetensors) |
|---|---:|---:|---|
| 10% | 858,313,332 | 864,000,000 | `86aed58da1cbcdc6c800780390a02c3f26c755464728bb04702c09871ad781ee` |
| 20% | 1,655,576,145 | 1,728,000,000 | `6eb5f1843d7ad6781977d810066e3a6e558ef831659b50d46d9933d0eb95f7ba` |

B includes a 35,685-byte build receipt; the weight container alone is 1,655,540,460 bytes. Both containers embed local Qwen runtime assets. A restores learned centroids, low-rank corrections and the vocabulary predictor. B decodes QTIP then sets selected flat row-major positions to zero in the decoded weight. The two weights are not interchangeable.

[All R52 candidate results](evidence/round52.txt) · [Earlier methods and full source](ARCHIVE.md). Complete local evidence, failure examples and the analysis bundle are retained privately for report work. Do not mark the final form verified until the official end-term procedure passes on the actual published submission.

## Closeout verification

On Pandu, both exact packages were decoded with the standalone CPU path, offline. For A, the reference was a fresh restore with the historical R52 code. For B, it was the research restore with a receipt for the selected package hash. For **each** model, all 723 tensor keys, shapes, dtypes and SHA-256 digests of the tensor bytes matched. The runtime configuration, tokenizer and template files also matched. This checks numerical equivalence of the decoder, not TA accuracy or an official evaluator pass.

The retained working set includes the two exports, the R14 short2500 source, each finalist’s immediate parent (R43 `a_hidden` and R49 `b_qtip_out4`), selected training inputs, and report evidence. The finalists do not need those parents at inference. The source and parents are retained only through submission in case the compression recipe is needed. Retired experiment weights and optimizer states cannot be recovered from Git; only their code, recipes and tracked results can.
