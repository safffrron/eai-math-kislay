# Results

`week01-results.json` records the physical artifact evaluation. The artifact
was restored to BF16 and evaluated with the exact 30,000-token output allow-list
stored in `compressed.ptz.keep_ids.json`. Recorded results used a 32,768-token
cap; the submitted evaluation pipeline defaults to 65,536.

Compute and record the immutable artifact digest before the Hugging Face upload:

```bash
sha256sum checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz
```
