# Round `r07_mlp3_probe`

- finished: 2026-08-08 01:18  (1.1 h)
- suite: `gate`, max_new_tokens 32768
- decoding: greedy, repetition_penalty 1.35
- quantizer: RTN, group size 128
- configs: m3l6a8e8

```
==========================================================================
QUANTIZATION SWEEP
==========================================================================
config                      GB    bpw     acc   trunc  mean tok
---------------------------------------------------------------
m3l6a8e8_rp135            2.61   4.96   0.030   0.950     31513
bf16 (ref)                8.41  16.00   0.950   0.050     11128
```

Raw subprocess logs are in `logs/`. Per-run generations and summaries are
in the `quant_*` directories beside this file.
