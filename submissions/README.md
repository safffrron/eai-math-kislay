# Submission templates and release boundary

The actual TA-facing repository is
[safffrron/CS6013](https://github.com/safffrron/CS6013), not this research tree.
Published checkpoints live on Hugging Face. Never republish a frozen release
as part of repository housekeeping.

| Directory | Purpose |
|---|---|
| `r09_bucket_b/` | Historical first packed-B API prototype |
| `week01_track1_20/`, `week01_track1_40/` | Week1 source templates |
| `week02_track1_20/`, `week02_track1_40/` | Week2 source templates |
| `week05_compression10/`, `week05_compression20/` | Week5 offline templates |
| `midsem/` | Week08 selection and compression/reproduction pipeline |
| `track2/` | Historical CUDA implementation justifications |

Some wrappers are intentionally identical: exporters create independently
installable submission folders. Deduplicating them through research-repository
imports would break standalone evaluation. Templates are not proof that a
release was uploaded or a form submitted; use
[release status](../docs/operations/MIDSEM-SUBMISSION.md) and exact receipts.

Offline reconstruction does not download base-model weights. Setup/downloads
need network access or pre-provisioned files/dependencies. Track2 explanations
are prospective packed-kernel designs, not measured speedup claims.
