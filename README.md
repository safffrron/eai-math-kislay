# Compressing Qwen3.5-4B for competition math

CS6013 · Fall 2026 · 52 rounds of experiments. This archive contains the research findings, the final report and the offline decoder. It does not store model weights or training data.

| Track 1 target | Selected method | Measured size | Local November HMMT |
|---|---|---:|---:|
| 10% | R44 · learned codebooks and two-stage distillation | 9.9185% | 0/30 |
| 20% | R52 · QTIP with anchored weight deletion | 19.1317% | 18/30 |

The 20% model solved five more November problems than its parent, but lost ground on both transfer sets. The 10% model remained weak on competition questions. These are local results, not hidden-test scores.

[Final report](docs/final-report.pdf) · [Results and trade-offs](docs/FINAL.md) · [All rounds and original training code](docs/ARCHIVE.md)

## Offline decoding

Install the package with `pip install -e .` first. Supply a directory containing the matching `model.safetensors` for [10%](https://huggingface.co/safffrron/25M2111-Final-Compression10-Submission01) or [20%](https://huggingface.co/safffrron/25M2111-Final-Compression20-Submission01). For example:

```bash
python -m eaimath.restore --target 20 --checkpoint_path ./compressed-20 --output_path ./restored-20
```

The decoder checks the file hash and target before reconstructing BF16 weights. Use an empty output directory with about 8.5 GiB available. Decoding needs no network, reference weights or GPU.
