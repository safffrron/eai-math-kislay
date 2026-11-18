# Final checkpoint plan

Submit one size-eligible Track 1 model per target (10%, 20%). The announced test is **HMMT-level, not necessarily HMMT**. The deadline is 23 November 2026 at 11:59 pm; leave time for offline decompression and official evaluation verification.

1. Run the [frozen R52 comparison](../../experiments/rounds/r52_final_frontier/ROUND.md). For A, test whether a different low-bit representation improves on R44 offline-JSD. For B, compare against **both** R49 QTIP-out4 and R51 sparse32. No C training for this checkpoint.
2. Compare eligible packages using matched HMMT generations, paired wins/losses, November HMMT and the separate hard panels. Do not promote on training loss or on the best seed. If there is no convincing improvement, retain the strongest confirmed fallback.
3. Record the decision in the [shortlist](CANDIDATE-SHORTLIST.md). Verify the exact selected artifacts before submitting. Prior scores and passed tests do not certify a new release.

The previous decision log is in [planning history](../history/PLAN-THROUGH-R52-STARTUP.md). Its older proposals are not pending jobs.
