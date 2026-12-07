# Track 1 final release

November 23: the TA's [Final evaluator](https://github.com/lavinianongbri/cs6013/tree/ad04e9004eec2b488053f44a07e9aded119d1927/CS6013Fall_ProjectEvalFinalScript) accepts `Final`. Both pairs below are published. The two course code folders are at commit `b5cecb170f689952a7a2be3bdf13c1aed29ba824`. The public 10% and 20% HF revisions are `6cc45fa03fcaeabdd4f8b6ead36a840179cb6eae` and `ba00f1ea15407b094aba82da51f9970c8bd759f3`, respectively. The 10% compressor reproduced the published weights byte for byte from the Week08 parent with retained learned factors. This is not a claim that the original training run from the base model was replayed. No Google Form was filed by the release checks.

Final receipt: both `Final/Submission01` rows returned `ok` with **2 parsed and 2 correct out of 2** on the public sample. Size fractions: 0.099185 and 0.191317. On Pandu both TA phase scripts ran directly, with the course public-release scorer and `LIMIT=2`; the Final subdirectory does not bundle a scorer. Disregard an earlier empty run (`--limit 0`). Local receipt: `.work/final-release/results/Final-official.csv`; Pandu: `.work/final-release-nov23/ta-v6srzuq6/results.csv`. This is compatibility evidence, not a hidden-test score.

## Earlier staging history (superseded by the Final release)

The TA clarified on November 20: a `WeekNN` label may be used for interim
testing; support for `Final` is planned. Do not reuse Week08 or publish a
temporary week as the final submission. The final PDF permits `Final` for
new entries. The public weekly evaluator at
[`31e1a8d`](https://github.com/apd10/CS6013Fall_ProjectEval/blob/31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64/eval.sh)
rejects that label. On the current public revisions, offline calls to the
weekly and midsem format validators accepted both targets with a `Week07`
test fixture and rejected both with `Final`. This was a **format-only** test:
no Week07 remote was created. Use `Final` on both sides for publication once
the updated evaluator is available and verifies that exact spelling.

| Target | GitHub path in `safffrron/CS6013`, branch `main` | HF model in `safffrron` | Official size fraction (private copy) |
|---|---|---|---:|
| 10% | `25M2111/Final/Compression_10/Submission01` | `25M2111-Final-Compression10-Submission01` | 0.099185 |
| 20% | `25M2111/Final/Compression_20/Submission01` | `25M2111-Final-Compression20-Submission01` | 0.191317 |

Pandu: `.work/final-private/`. The per-target private `hf/` directories hold
only the selected `model.safetensors`; the decoder trees and receipts are
separate. `encoder-provenance/index.json` identifies archived scripts,
retained source hashes and missing historical inputs. The Bucket A immediate
parent and final training rows survive. The 30,000 retained IDs and predictor
used to initialize A were recovered from the exact midterm parent, independently
of the missing original `shared.pt` serialization. The original R38–41 splits were not
found at the archived paths. Do not substitute another corpus and call it
the same replay. Neither encoder has been certified by a from-base run.

The sample rehearsal calls the course size meter, visual zeroer, BF16 vLLM
server and official sample grader. It does not clone a published student URL,
exercise a released student's `uv sync`, or replace a verified result from
the final grader. Its dataset has two public examples, with a **per-question**
32,000-token cap. Scores on these examples are compatibility checks only.

Private rehearsal on Pandu: both exact packages passed measurement and
visual-zero preprocessing, and restored offline in the course environment.
Both models generated nonempty responses to both questions. The 10% model
parsed 2/2 and answered 1/2 correctly; the 20% model parsed 2/2 and
answered 2/2 correctly. The isolated 20% encoder draft bundles the original four
training/calibration files, the selected source code, and pinned QTIP and
deletion code; no pretrained parent weights are bundled. Its CUDA 12.6
dependency lock resolved, and a tiny CPU fixture exercised the QTIP
round-trip and the deletion mask's backward pass. That is not a full-size
training replay.

Release gate: finalize standalone compressors and dependencies, check that
the updated evaluator accepts the planned URLs, publish new entries, independently fetch both releases,
check hashes and targets, and verify the actual four URLs. Do not mark the
form verified on a private rehearsal alone.
