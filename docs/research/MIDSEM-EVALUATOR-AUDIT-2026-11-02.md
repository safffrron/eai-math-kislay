# Published midsemester evaluator audit

Inspected 2 November 2026. This is a read-only source audit, **not a successful
end-to-end evaluator run**. No training, research environment, running R49
recipe, submitted GitHub folder or Hugging Face model was changed.

## What was inspected

Repository: [lavinianongbri/cs6013](https://github.com/lavinianongbri/cs6013).
Pinned commit: [0a7f1840b6bdf35079dcb9a62db4b554ff9e512a](https://github.com/lavinianongbri/cs6013/commit/0a7f1840b6bdf35079dcb9a62db4b554ff9e512a),
committed 1 November 2026 with message `MidSem`. Use the nested
`CS6013Fall_ProjectEvalMidSemScript/` directory, **not** the older root
`evaluation/` directory. Inspected the tracked tree, configuration, both phases,
server launch/reuse, size accounting and dataset metadata. No shell pipeline
from the external repository was executed.

Our Week05/Week08 verification used the other official repository,
`apd10/CS6013Fall_ProjectEval`, pinned at `31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64`,
with the recorded CUDA 12.9 wheel-source adjustment. Those successful checks
do not certify this later, separately published midsem checkout.

## Confirmed alignment and differences

The nested [configuration](https://github.com/lavinianongbri/cs6013/blob/0a7f1840b6bdf35079dcb9a62db4b554ff9e512a/CS6013Fall_ProjectEvalMidSemScript/configs/eval_config.yaml)
has a byte-for-byte identical instruction string to our
`scripts/188_eval_week5_budget.py`, which R48/R49 use. A local YAML/AST comparison
confirmed equality without executing the external evaluator.

| Setting | Published midsem | R48/R49 |
|---|---|---|
| Max generated tokens per request | 32,000 | 32,000 |
| Temperature / top-p / top-k | 1 / .95 / 20 | Same |
| min-p / presence / repetition penalty | 0 / 1.5 / 1 | Same |
| Thinking template flag | Enabled | Enabled |
| Model dtype | BF16 in phase2 launch | BF16 |
| Context | 33,000 by default | At least 33,000, expanded if needed for a long prompt |
| Execution | OpenAI-compatible API, default 30 concurrent requests | Offline vLLM API, 64-prompt chunks, configurable active sequences |
| Runtime | Preinstalled conda env; version is logged on server start | Pinned vLLM 0.19.1 research environment |
| Request seed | Actual math client absent from upload | 4510, second contest seed 4520 |

The [phase2 launcher](https://github.com/lavinianongbri/cs6013/blob/0a7f1840b6bdf35079dcb9a62db4b554ff9e512a/CS6013Fall_ProjectEvalMidSemScript/phase2_eval.sh)
uses one GPU, BF16 and language-model-only inference. The shell defaults are
35% GPU memory and 128 active sequences, both overridable. Do **not** copy those
capacity defaults onto Pandu just to mimic scoring; they are not accuracy or
compression targets. The actual conda environment/version requires its run log.
Model-path checks are present before reusing an existing vLLM server; there is
no evidence here that the equal historical B/C scores were caused by reuse of
the wrong live model. Source inspection alone cannot audit completed TA runs.

## Offline evaluation and size accounting

[Phase1](https://github.com/lavinianongbri/cs6013/blob/0a7f1840b6bdf35079dcb9a62db4b554ff9e512a/CS6013Fall_ProjectEvalMidSemScript/phase1_fetch.sh)
downloads code/checkpoints, prepares dependencies and measures compressed text
storage on the networked node. Phase2 consumes these local files, invokes our
`decompress.py`, then serves the restored model. It exports the uv/HF/Transformers
offline flags. Credentials belong to phase1, not the compute-node decompressor.

The [measurement helper](https://github.com/lavinianongbri/cs6013/blob/0a7f1840b6bdf35079dcb9a62db4b554ff9e512a/CS6013Fall_ProjectEvalMidSemScript/measure_checkpoint_bits.py)
counts nonvisual tensor storage bits for safetensors/torch files. The denominator
remains 8.0585 GiB (the script labels its binary unit `GB`). It now also explicitly
recognizes `.czip` DEFLATE-block sizes. This is container support, not evidence
of a stronger quantizer or permission to conceal required model data.
Our uint8-stream safetensors packages remain on the ordinary tensor-accounting
path; the conservative total-file ceilings remain unchanged. Phase1 zeros
visual tensors before decompression; our text-only restore already avoids
reliance on those tensors. No post-submission edits are needed on this evidence.

## The public checkout is not a complete reproducer

The midsem phase2 changes into its own script directory and calls
`evaluation/run_eval.py` with `--config`, `--dataset`, `--port`, `--limit`,
`--max-new-tokens` and `--max-concurrency`. But the nested `evaluation/` and
`pyproject.toml` are absent from the published tree. The root
[run_eval.py](https://github.com/lavinianongbri/cs6013/blob/0a7f1840b6bdf35079dcb9a62db4b554ff9e512a/evaluation/run_eval.py)
only declares `--config`; its common module loads GPQA and grades A/B/C/D choices.
It is **not a substitute for the missing math client**. Its request seed 42 is
therefore not established as the midsem math evaluation seed.

Consequences: the published folder cannot be reproduced end-to-end as checked
out; the exact math answer-normalization/checker, seed, handling of reasoning
versus answer content, and installed runtime cannot all be established here.
This is a publication/reproducibility gap, **not evidence that the TAs graded
the models incorrectly**. Their local working directory may contain the
unpublished files.

Minimal clarification needed for a faithful replay: the matching nested math
`evaluation/` files and dependency manifest, plus the actual phase2 configuration
line and vLLM/version line from the completed run. Do not execute this incomplete
snapshot over the research environment or replace our evaluator with GPQA code.

## Dataset evidence and research implications

The uploaded Arrow file under
[`datasets/hmmt_feb_50`](https://github.com/lavinianongbri/cs6013/tree/0a7f1840b6bdf35079dcb9a62db4b554ff9e512a/CS6013Fall_ProjectEvalMidSemScript/datasets/hmmt_feb_50)
contains 50 rows: 17 from 2023, 17 from 2024, 16 from 2026. Columns are problem index,
problem, answer, year and ID. Arrow metadata/counts were inspected locally;
the file SHA256 is `077258f85d0bb9f136036e88f0f78728c73337dc9d201836968b4a05235bca35`.
This is a plausible released midsem test panel, **not proof of which dataset
override was used**: the checked-in default still points to a two-row sample.

Our main560 is dominated by MATH500, whereas the current contest63 combines
AIME 2026 and HMMT Feb 2026. Neither is the same as this HMMT 2023/24/26 selection.
Thus 90%+ local main accuracy is not directly comparable to 40–48% midsem
accuracy. The contest/domain mix is a more consequential known difference than
our already-matched sampling settings. If this 50-row dataset was used, the
reported 40%/48% correspond to 20/24 correct; that interpretation is conditional
until the actual run configuration is supplied.

Public [MidSem results](https://apd10.github.io/CS6013_Fall26/leaderboard/midsem/)
CSV checked 2 November: our A/B/C rows score 2/40/48 in both tracks, with achieved
compression 9.7962/19.8255/36.6574%. A is not zero. These scores are not a reason
to infer corruption or benchmark saturation. Retain the published test panel
as evaluation-only; do not add its questions/answers to training. Once the math
client is complete, replay the submitted checkpoints, new QTIP B/HQQ6 C and a
matched BF16 reference on the same policy. Keep R49 running with its frozen
contract; this audit changes no ongoing experiment.
