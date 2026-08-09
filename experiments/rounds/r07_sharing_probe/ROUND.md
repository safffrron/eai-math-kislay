# Round `r07_sharing_probe`

- finished: 2026-08-08 06:19  (0.9 h)
- suite: `gate`, max_new_tokens 32768
- decoding: greedy, repetition_penalty 1.2
- quantizer: RTN, group size 128
- MLP sharing: 4x, mean init, **no recovery training**
- configs: m4l6a8e4

```
==========================================================================
QUANTIZATION SWEEP
==========================================================================
config                      GB    bpw     acc   trunc  mean tok
---------------------------------------------------------------
m4l6a8e4_rp12_sh4         1.81   5.32   0.000   0.460     28836
bf16 (ref)                8.41  16.00   0.950   0.050     11128
```

Raw subprocess logs are in `logs/`. Per-run generations and summaries are
in the `quant_*` directories beside this file.
