# Track 1, 10%, Final

Requires Python 3.11 or 3.12 on Linux. Run `uv sync` inside this folder.

To evaluate, supply the downloaded **Final 10%** directory:

    uv run python decompress.py --model_name Qwen-3.5-4B --checkpoint_path /local/final10 --output_path /tmp/restored10

This is offline. It restores full BF16 Qwen weights from a learned mixed low-bit package.

To recreate the submitted package, supply the previous compressed **Week08 10%** checkpoint (safffrron/25M2111-Week08-Compression10-Submission01) in a local directory:

    uv run python compress.py --model_name Qwen-3.5-4B --checkpoint_path /local/week08_10 --output_path /tmp/compressed10

The default uses the released fitted BF16 rank-four factors; it does not train again, download a model, or copy a bundled final checkpoint. For a GPU refit using the bundled original training/validation rows, add `--refit-teacher /local/short2500_bf16` (the historical adapted 4B teacher, not the compressed student). Use a fresh output directory for each invocation. Refitting is not guaranteed to be byte-identical across hardware.
