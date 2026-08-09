# Round `r09_bucket_b_artifact`

Status: **built; awaiting Pandu results**.

Round 9 converts Round 8's Bucket-B mechanism into the object the course can
actually score.  It does not create Checkpoint 4; project checkpointing is
deferred until Round 10 is complete.

## Questions

1. Can the calibrated `m3l3a8e8` values be repacked into a self-contained
   artifact below the conservative 1.6824 GB ceiling without materially changing
   the weights?
2. Does storing only 30,000 original-id embedding rows preserve the 0.860 GPTQ
   result when the artifact is expanded back to the evaluator's full BF16 shape?
3. Do omitted input embedding rows matter on the public gate/checkpoint prompts?
4. Does the complete compress/decompress path survive the 100-problem gate and,
   conditionally, the 560-problem checkpoint tier?

## Fixed primary candidate

- source: Round 8 GPTQ `m3l3a8e8`, GAR, group size 128
- vocabulary: 30,000 ids ranked only on verified, disjoint MATH-training traces
- embedding representation: selected original-id rows at 8 bits; omitted rows
  reconstructed as zero
- body: MLP/GDN 3 bits, full attention 8 bits, protected recurrence/norm/bias
  tensors BF16
- decoding: greedy, repetition penalty 1.20, 32,768-token cap

The original token ids are intentionally retained.  The supplied course
evaluator restores the original tokenizer, so renumbering a physical tokenizer
would be overwritten.  Hugging Face restoration writes `suppress_tokens` for
every omitted output id; vLLM evaluation receives the exact same fixed keep-set
explicitly.

## Isolation controls

The same artifact is restored three ways:

| fill for omitted embedding rows | submission-valid | purpose |
|---|:---:|---|
| zero | yes | primary B0 candidate |
| mean kept row | yes | deterministic alternative requiring no stored bytes |
| original base row | **no** | isolates input-row loss; cannot support a size claim |

The controls use 30 gate problems. A fourth zero-fill run omits the explicit
vLLM keep-set to reveal whether the restored `generation_config.json` alone is
portable to that backend. This is a deployment diagnostic, not an alternative
quality estimate. The zero-fill primary uses all 100 and
automatically advances to the 560-problem tier only if accuracy is at least 0.78,
parse rate at least 0.85, and accuracy among finished generations at least 0.90.

## Evidence to return

After the runner completes, paste:

```bash
python scripts/18_collect_round9.py
```

Paste its complete `ROUND 9 EVIDENCE` block. It contains the artifact byte count,
margin and reconstruction errors; vocabulary coverage; every available result;
and all diagnostic lines from the runner and shard logs.
