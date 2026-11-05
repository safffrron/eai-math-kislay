# R49 review — 5 November 2026

Owner-supplied evidence.json, failure-examples.json and final-evidence.txt report
COMPLETE.16 builds pass physical size/exact roundtrip;4 A screen stops and1 B
identity selection are explicit, not runtime failures. This review does not
independently inspect every raw generation or certify the official evaluator.

| Candidate | Main/560 | GSM/400 | Contest responses/126 | R49 fresh/1024 |
|---|---:|---:|---:|---:|
| A retained R44 |243|143|3|555|
| B submitted tile |507|343|71|962|
| B QTIP parent |516|370|69|984|
| **B QTIP out4** |511|377|76|990|
| B out+attention4 |509|366|74|989|
| C uniform6 |515|376|82|988|
| C QTIP |521|383|78|993|
| **C HQQ6/embed4** |527|372|77|999|
| C GPTAQ GDN8/embed8 |519|378|80|994|
| C QTIP gain KD |518|377|80|990|

B out4 is1,653,024,430bytes, adding31,457,500bytes to QTIP. It fixes15/fails9
parent fresh cases (paired exact two-sided p≈.307), but loses5main. Retain both,
not an unconditional/statistically established winner. Contest gains are6AIME
and1HMMT response; two seeds share63questions. Attention-only/down upgrades
did not help broadly. New C GPTAQ is a compact2,708,636,710byte alternative;
HQQ remains main/fresh leader, uniform6 contest leader, QTIP GSM leader.
HQQ embedding8 costs329MB and loses8main answers: more bits is not monotonic
under sampled generation. R49 fresh differs from R48;999is not a model upgrade.

All four new A models0/32. Gain recovery reduces validation KL about79%, yet
generation remains repetitive/collapsed. These are fixed-code1.9M-parameter
channel-gain tests, not proof that A or full-representation training is closed.
The retained A's243main versus3/126contest shows a real difficult-reasoning gap.

Important selection restriction: B CE reduces its own validation loss1.103→.627,
but KL.0346→.5215. The KL+.1CE selector chooses step0, so the learned CE policy
was never generation-tested. Do not record this as evidence that CE cannot help.
C KD's mixed objective improves while KL itself worsens. Loss proxies do not
substitute for generation-based checkpoint decisions.

Failure excerpts: B out4/HQQ both omit240 dollars of plates in a vest-price
problem (350 instead of110); long algebra restarts truncate at32k. HQQ fresh
has24finished wrong/1truncated, so longer output alone cannot solve its gap.
A fresh has432finished wrong/37truncated. One B main answer `3<lambda<=4`
matches reference `(3,4]` mathematically but is scored wrong; some GSM wording
is ambiguous. Keep original scores; any checker audit must apply uniformly.
Excerpts are deterministic samples, not an exhaustive taxonomy.

Decision: retain out4, QTIP B, HQQ C, uniform6, QTIP C and functioning R44 A.
R50 changes teacher/capacity/horizon and checkpoint selection, rather than a
new sweep of scalar gains. No frozen CS6013/HF submission changed.
