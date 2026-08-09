# Round `r06_bucketC`

- finished: 2026-08-07 20:41  (2.3 h)
- suite: `checkpoint`, max_new_tokens 32768
- decoding: greedy, repetition_penalty 1.2
- quantizer: RTN, group size 128
- configs: m5l6a8e4, m5l6a8e8

```
==========================================================================
QUANTIZATION SWEEP
==========================================================================
config                      GB    bpw     acc   trunc  mean tok
---------------------------------------------------------------
m5l6a8e4_rp12             2.86   5.44   0.905   0.082      9968
m5l6a8e8_rp12             3.18   6.04   0.912   0.075      9478
bf16 (ref)                8.41  16.00   0.950   0.050     11128
```

Raw subprocess logs are in `logs/`. Per-run generations and summaries are
in the `quant_*` directories beside this file.
