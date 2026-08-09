# Round `r07_bucketB_decoding`

- finished: 2026-08-08 00:14  (0.8 h)
- suite: `gate`, max_new_tokens 32768
- decoding: greedy, repetition_penalty 1.5
- quantizer: RTN, group size 128
- configs: all3

```
==========================================================================
QUANTIZATION SWEEP
==========================================================================
config                      GB    bpw     acc   trunc  mean tok
---------------------------------------------------------------
all3_rp15                 1.65   3.14   0.000   0.660     24786
bf16 (ref)                8.41  16.00   0.950   0.050     11128
```

Raw subprocess logs are in `logs/`. Per-run generations and summaries are
in the `quant_*` directories beside this file.
