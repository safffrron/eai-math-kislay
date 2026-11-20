# Efficient AI · Qwen3.5-4B compression

CS6013 semester project. The research run is complete. This repository keeps the findings and the offline restore code for the two final **Track 1** selections. It is not the TA submission repository.

| Target | Selected checkpoint | Local November HMMT |
|---|---|---:|
| 10% | R44 `a_offline_jsd_p2` | 0/30 |
| 20% | R52 `b_delete_anchor_s128` | 18/30 |

[Final evidence and trade-offs](docs/FINAL.md) · [Semester findings and original code](docs/ARCHIVE.md) · [Earlier course submissions](https://github.com/safffrron/CS6013). No final upload, form submission, or official evaluation is implied by these numbers.

To decode a selected package on Pandu in the existing `eai` environment, from the checkout root:

```bash
PYTHONPATH=src python -m eaimath.restore --target 10 --checkpoint_path checkpoints/r44/packages/a_offline_jsd_p2 --output_path .work/verify-final-a
PYTHONPATH=src python -m eaimath.restore --target 20 --checkpoint_path checkpoints/r52/packages/b_delete_anchor_s128 --output_path .work/verify-final-b
```

Use an empty output directory. No GPU, reference weights, login, or network is needed for decompression. Each BF16 restore occupies about 8.5 GiB. For final submission the separate course evaluator still needs to pass.
