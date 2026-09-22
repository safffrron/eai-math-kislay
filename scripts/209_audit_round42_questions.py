#!/usr/bin/env python3
"""Materialize the full, question-only R42 review. Never change recorded scores.

Indices refer to the exact user-supplied 256-row file; the digest is frozen on
first archival. Unflagged means no obvious statement/scalar-label mismatch was
noticed, NOT independently proved correct. Review followed exposure to R42
failure excerpts: it is post-hoc triage, not blinded benchmark certification.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

# Every question was read, including its scalar answer. Flags are intentionally
# conservative: preserve the source and quarantine, rather than invent labels.
FLAGS = {
3: ('ambiguous', 'Ordered versus unordered orbit-length lists is unspecified.'),
8: ('answer_type', 'Requests all bounded functions; gold 0 does not specify the function.'),
11: ('review', 'Total quotient ring dimension claim needs ring-theoretic assumption review; reduced alone is not a proof.'),
12: ('answer_type', 'Requests a function, while the reference is a bare scalar 0.'),
23: ('ambiguous', 'Tetration height is defined for integer n but 2&x uses arbitrary real height.'),
31: ('answer_type', 'Requests constant functions, not their numeric value explicitly.'),
32: ('answer_type', 'Requests eigenvalues AND eigenvectors; scalar 1 is incomplete.'),
35: ('missing_premise', 'Decomposition parameters/dimension are unspecified; x_(l+1)>2x_(l+1) is malformed as a stopping rule.'),
38: ('nonunique', 'Any lower bound is requested; negative numbers also qualify, not just 0.'),
43: ('answer_type', 'Requests a distribution, whereas 1 is the point of concentration.'),
51: ('answer_type', 'Asks whether a limit is finite; a yes/no proof need not output numeric 0.'),
54: ('ambiguous', 'Sphere over a planar region does not explicitly select the upper hemisphere; both hemispheres cancel xyz.'),
56: ('answer_type', 'Two products requested: the cosine product is positive, sine product is zero; single 0 omits one.'),
58: ('contradiction', 'At x=0, f(0)f(1)=0 but exp(0)=1. No differentiable function satisfies the stated premises.'),
59: ('missing_premise', 'Integrand is 1/(2 sinh x), singular at 0. Ordinary improper integral diverges; zero requires principal value.'),
62: ('answer_type', 'Requests a function; gold 0 encodes the zero function without an answer contract.'),
63: ('missing_premise', 'No sign/stability assumptions on a,b,c or constants; the displayed exponentials need not decay.'),
64: ('ambiguous', 'Vector c is multiplied by scalar u where a spatial transport derivative appears intended.'),
68: ('ambiguous', 'Compression rate convention and distribution unspecified: retained fraction versus reduction have opposite zero/one answers.'),
72: ('missing_premise', 'For a cubic cellulation, Euler gives chi=-f12; it fixes four 12-gons, not the number of hexagons.'),
74: ('missing_premise', 'Probabilities of negation and implication omitted; positive implication probability permits tautologies such as x->x.'),
77: ('answer_type', 'Asks whether a homology group is trivial; yes is not numeric 0. Manifold dimension also implicit.'),
78: ('missing_premise', 'For a fixed exterior point p, distance is ||p||-1>0, not universally 0; point is unspecified.'),
93: ('answer_type', 'Requests whether 1331 has a property and justification, not the number 1331.'),
96: ('missing_premise', 'Parameter v is unspecified; prime constraints depend on it.'),
101: ('answer_type', 'Proof request; supplied 2 merely repeats the claimed bound.'),
106: ('review', 'Requests all complex solutions but gives only 0; completeness needs independent verification.'),
114: ('answer_type', 'Requests all positive functions; numeric 2 does not state f(x)=2.'),
116: ('answer_type', 'Asks whether intersection is zero; a correct Yes is not numeric 0.'),
120: ('missing_premise', 'Asks how many primes p, but p does not occur in the equation or constraints.'),
133: ('nonunique', 'Both statements 1 (finite sets) and 3 (equal cardinalities) are true.'),
136: ('answer_type', 'Proof request, not a numeric answer question.'),
137: ('missing_premise', 'Dimension and nonzero-vector condition omitted. In dimension>=3 there are infinitely many such orthogonal maps.'),
140: ('ambiguous', 'Alternating n-linear forms on an n^2-dimensional matrix space differ from determinant on n column vectors.'),
142: ('answer_type', 'Asks whether a limit equals 1; yes/no response versus numeric label.'),
144: ('answer_type', 'Requests a density including support; scalar 1 alone is incomplete.'),
149: ('answer_type', 'Asks whether a tail limit is 0; correct yes/proof need not print 0.'),
151: ('missing_premise', 'Proof request; path/domain conditions for complex integral and definition of g are not supplied.'),
153: ('missing_premise', 'Linear polynomial and meaning of parameter c are undefined (slope or intercept).'),
155: ('missing_premise', 'Value at x=0 not defined; needs the usual smooth extension before asking for Taylor series.'),
159: ('answer_type', 'Asks whether integral limit is zero; correct yes/proof versus numeric 0.'),
160: ('answer_type', 'Asks whether correlation approaches zero; correct yes/proof versus numeric 0.'),
162: ('leakage', 'Problem literally supplies the answer. Also contains singular tangent/secant terms requiring integration review.'),
170: ('answer_type', 'Asks whether conclusion follows; numeric 0 is not an explicit boolean convention.'),
171: ('answer_type', 'Requests all harmonic functions; gold 0 represents a function.'),
172: ('missing_premise', 'Refers to given KKT conditions that are absent, as is the feasible set.'),
175: ('answer_type', 'Asks whether ratio converges to zero; correct yes/proof versus numeric 0.'),
177: ('review', 'Claimed constant 3 tree stretch for all square grids needs independent verification and n restrictions.'),
178: ('ambiguous', 'Intends maximum number of edge-disjoint cycles but does not explicitly say maximum.'),
180: ('answer_type', 'Asks whether entropy is zero; correct yes/proof versus numeric 0.'),
181: ('missing_premise', 'No curve specified; count of graph-compatible rotations is not universally two.'),
183: ('ambiguous', 'Plane in R4 can mean two-dimensional plane or hyperplane; 11 matches a hyperplane.'),
186: ('review', 'Equal PR and RQ is attributed to cyclicity, which does not imply equality; full geometry needs checking.'),
189: ('review', 'All possible n requested, not a minimum. Scalar 2 may not exhaust possible constructions.'),
190: ('missing_premise', 'Two other trihedral angles unspecified; volume optimization depends on their geometry.'),
192: ('nonunique', 'Asks for a positive integer solution, not the least; other congruent heights can qualify.'),
195: ('nonunique', 'Asks for any deficient-number example; a single reference 14 cannot validate all correct examples.'),
196: ('answer_type', 'Asks whether exactly one Fibonacci number has a property, not the number 2.'),
198: ('answer_type', 'Asks whether limit exists/equal to 1; yes/proof versus numeric 1.'),
199: ('missing_premise', 'No lower bound on n; literal smallest positive n=1 has no twin-prime pair in [1,2].'),
201: ('answer_type', 'Asks whether density is zero; yes/proof versus numeric 0.'),
206: ('missing_premise', 'S_n is not defined. If partial sum is intended, recurrence also needs an independent gold check.'),
213: ('suspect_gold', 'Non-real finite subfield need not be stable under conjugation. A non-real cubic root generates degree 3 over its real intersection Q.'),
215: ('missing_premise', 'Divisibility conclusion requires integer a_i; statement only says numbers.'),
216: ('answer_type', 'Requests a group of homomorphisms, not a scalar.'),
219: ('answer_type', 'Requests all functions; scalar 0 does not explicitly state the zero function.'),
226: ('review', 'A universal maximum consecutive-square claim under arbitrary leading coefficient needs independent verification.'),
228: ('contradiction', 'If a positive lower-bound c works, c/2 works too; there is no smallest positive c. Covering definition also missing.'),
230: ('answer_type', 'Requests the analytic property restricting convergence, not the radius itself.'),
233: ('suspect_gold', 'Counterexample f(x)=e+1 satisfies the condition for every x, but f(log 2)=e+1, not 3.'),
240: ('nonunique', 'Asks for a bound, not the exact norm; e.g. 2 is also a valid upper bound.'),
243: ('missing_premise', 'No stability assumption on A. A=0 gives identity; A=I diverges.'),
249: ('answer_type', 'Asks whether probability equals 1; yes/proof versus numeric 1.'),
250: ('answer_type', 'Asks whether event has probability 1; yes/proof versus numeric 1.'),
251: ('missing_premise', 'Random sign-vector sampling unspecified/malformed; n=2,a1=a2=1 permits zero sums with positive probability.'),
252: ('missing_premise', 'No sampling process, support or independence assumptions; an element can have probability zero.'),
255: ('ambiguous', 'Polynomial has no specified inverse branch. Local inverse through x=0 gives 1, not an unambiguous global inverse.'),
}


def audit(rows):
    if len(rows)!=256 or len({r['example_id'] for r in rows})!=256:
        raise ValueError('Expected the supplied 256 unique questions')
    if rows[233]['example_id']!='deepmath:4699' or rows[243]['example_id']!='deepmath:13936':
        raise ValueError('Review is for the frozen R42 ordering, not another dataset')
    return [{**r, 'review':dict(index=i,status=FLAGS.get(i,('no_obvious_issue','Read for scalar-answer compatibility and statement completeness; mathematical gold not independently certified.'))[0],
        reason=FLAGS.get(i,('', 'Read for scalar-answer compatibility and statement completeness; mathematical gold not independently certified.'))[1])}
        for i,r in enumerate(rows)]


def paired_subset_review(rows,evidence):
    good={r['example_id'] for r in rows if r['review']['status']=='no_obvious_issue'}
    output={}
    for n in ('a_hidden','a_fixed','a_fixed_constraint','a_move','a_move_constraint',
              'b_whole_weight','b_tile_weight','b_tile_activation','x_gdn'):
        allnet=net=0;flips=[]
        for seed in (4220,4230):
            p=evidence[f'{n}_audit_s{seed}']['paired']
            allnet+=len(p['won_ids'])-len(p['lost_ids'])
            net+=len(good&set(p['won_ids']))-len(good&set(p['lost_ids']))
            flips.append(dict(seed=seed,reference=p['reference'],
                retained_won=sorted(good&set(p['won_ids'])),retained_lost=sorted(good&set(p['lost_ids']))))
        output[n]=dict(original_net_across_two_seeds=allnet,unflagged_net_across_two_seeds=net,
            unflagged_questions=len(good),unflagged_mean_delta=net/(2*len(good)),
            flagged_net=allnet-net,paired_flips=flips)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
    raw=a.input.read_bytes();rows=audit([json.loads(l) for l in raw.splitlines() if l.strip()])
    result=dict(source_sha256=hashlib.sha256(raw).hexdigest(),reviewed=256,
        scope='Post-hoc statement/answer-contract triage after R42 failure exposure. Not a blind review or proof-certified clean benchmark.',
        policy='Freeze original R42 scores. Flagged rows are not used for R43 confirmation; no selective relabeling.',
        counts=dict(Counter(r['review']['status'] for r in rows)),rows=rows)
    evidence=json.loads(Path('experiments/rounds/r42_constraint_codes/reviewed-evidence.json').read_text())
    result['posthoc_paired_diagnostics']=paired_subset_review(rows,evidence)
    out=Path('experiments/rounds/r42_constraint_codes/reviewed-question-audit.json')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('rows','posthoc_paired_diagnostics')},indent=2))
