# Round `r07_groupsize3`

- finished: 2026-08-08 04:24  (1.1 h)
- suite: `gate`, max_new_tokens 32768
- decoding: greedy, repetition_penalty 1.2
- quantizer: RTN, group size 64
- configs: m3l3a8e8

```
==========================================================================
QUANTIZATION SWEEP
==========================================================================
config                      GB    bpw     acc   trunc  mean tok
---------------------------------------------------------------
m3l3a8e8_g64_rp12         2.30   4.37   0.000   0.990     32538
bf16 (ref)                8.41  16.00   0.950   0.050     11128
```

Raw subprocess logs are in `logs/`. Per-run generations and summaries are
in the `quant_*` directories beside this file.
