# Round `r07_vocab_probe`

- finished: 2026-08-08 03:18  (1.0 h)
- suite: `gate`, max_new_tokens 32768
- decoding: greedy, repetition_penalty 1.2
- quantizer: RTN, group size 128
- vocabulary restricted to 65,536 tokens
- configs: m5l6a8e4

```
==========================================================================
QUANTIZATION SWEEP
==========================================================================
config                      GB    bpw     acc   trunc  mean tok
---------------------------------------------------------------
m5l6a8e4_rp12_v64k        2.86   5.44   0.010   0.990     32466
bf16 (ref)                8.41  16.00   0.950   0.050     11128
```

Raw subprocess logs are in `logs/`. Per-run generations and summaries are
in the `quant_*` directories beside this file.
