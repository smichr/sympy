# F33m — Exact shallow ordering keys for dense narrow publication

2026-12-20. AI-assisted GPT-6.2. Standalone research prototype.
No production SymPy changes or new public API.

## Provenance and question

Continue from F33l committed to smichr/sympy:morph
ef5894fd3e9cff8b6108fab3e761dcb6c211c15a, journal smichr/ChatGPT:main
f71822c833820512f2b46542d33d287c55199844. Same reconciled source
package SymPy 1.15.0.dev0+g842f2ae, tree
d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, Python 3.13.5.
F33l audit rerun byte-identical to the published F33l_audit.log
(blob 122528f3cefeb60cfb0bc84cf6eb7c82ac3a9828).

F33k/l addressed wide products but did little for the narrow case.
Return to the #22240 source expression, specifically the F32z retained
partial workload: twelve maps of 42 of its 84 coefficient symbols with
small exact rational values. This is based on the reported expression,
not precisely the original reporter's full-coverage map sequence.
F32x's full one-hot 84-map control is separately checked; it follows the
unchanged strict route. In the partial profile, most Basic.compare
calls occurred during final nonflat publication. An actual captured
boundary has 73-80 terms, predominantly Mul of arity 2, 3 or 4.
There is no need to rediscover the class/arity and early flat factor
ordering by recursively comparing every pair.

## Exact ordering projection

Basic.compare first compares class (via _cmp_name), then
_hashable_content length, then lexicographic content comparison.
For these exact admitted ordinary types:

- rank: position of exact class name in the current class order
  table, guarded against missing expected classes, runtime table
  change and different Basic.compare implementation. Class-specific
  default comparisons are checked when initializing the experiment.
- Rational/Integer/singleton rational classes: exact comparison
  uses class rank then the two p,q contents. This is NOT numerical
  ordering of the rational values. Distinct singleton classes have
  their own ranks.
- Symbol: default assumptions imply identical assumptions content
  and content length; compare its exact string name. Decline for
  non-default assumptions or non-exact string.
- Pow: arity two; compare exact recursive payload of base and
  exponent, respecting class ranks and lengths.
- Ordinary Add/Mul opaque factors: exact class rank and arity,
  then delegate to the ordinary Basic.compare wrapper only for
  ties. No eager descent into their internal mathematical terms.

These factor keys are exact order keys, including compare equality,
not sort_key, a hash, approximate magnitude, coordinate choice or
expanded algebraic expression. The key does not change the objects.
Use lexicographic native tuple comparison to hoist the invariant
early comparison work out of a dense pairwise sort. For an ordinary
Mul at the root, arity is established first. Only then compare
one/two/all early factors. If the exact projected factors tie,
the original full comparator decides the remainder. Important:
do NOT append the next factor's projection after an inexact
projection of its predecessor; using the next factor is justified
only when the earlier comparison key denotes exact compare equality.

Policies:
- adaptive: actual published F33l.
- control: copied F33l adaptive kernels and explicit publication
  dispatch, same actual J.sort_products comparator.
- head: exact first factor key + ordinary full comparator tie-break.
- head2: exact first two factors + ordinary full comparator tie-break.
- shallow: exact factor keys for all root Mul args; opaque Add/Mul
  factors retain ordinary comparator tie-break inside their payload.

Key objects are transient per sort and do not enter expression args
or native contribution keys. No retention across sorts or maps;
a trial memo keyed by factor identity was not faster in the isolated
sorting experiment and is not a final policy. No change to
mathematical admission, exact key equality, shape proof, contribution
merging, ordinary Mul fallback, strict path, projection, sparse
publication or child DeltaAdd materialization. Only the dense
nonflat boundary uses the keys. Skip sorts smaller than 12 items,
known wide certificates (keep actual J.sort_products), root Mul
width >=32, unknown outer types and mismatched order table.
The width/sort-size gates are heuristics, not measured crossovers.
A decline during native key extraction uses the original comparator.
CPython list.sort extracts keys before ordering; the stable-sort
fallback was tested, including duplicate expression identities.
An opaque Add can contain other children because those internal
comparisons remain with Basic.compare. This is a restricted
internal research key, not a new general Basic ordering contract or
a guarantee for arbitrary monkeypatched class methods.

F33m copies the boundary, pending materializer and term kernels with
an explicit sort policy passed through, rather than monkeypatching
the real session. Dispatch between F33k-style term and adaptive
retained term once per map; actual adaptive promotion criterion is
unchanged. The control isolates this experimental dispatch from the
ordering effect. Only the standalone diagnostic sort-only command
temporarily intercepts J.sort_products to capture pre-sort ordinary
vectors; restore in finally before measuring anything. No permanent
patching of the running SymPy package.

## Verification

600+600+150 random sets (last cache disabled), 6,200+6,200+1,550
maps per policy, 55,800 comparisons against actual F33l adaptive.
All structural; 55,784 structural vs ordinary subs, sixteen exact
QQ-polynomial-equivalent relaxed differences across four distinct
maps. Per policy 1,750 strict, 12,200 partial; no random fallback.
Wide: 100 sets, 713 maps per policy, 2,852 additional structural
comparisons vs both references. New medium dense narrow workload:
60 sets, 420 maps per policy, 1,680 additional comparisons
structural vs both; all 420 head2 maps used native ordering keys
(13,311 sorted entries), unlike many small random sets which do
not reach the sorting threshold. Total 60,332 comparisons with
F33l, 60,316 structural vs ordinary and sixteen exact-equivalent.
Source srepr unchanged. Focused 453 maps per policy, 1,812
comparisons in each cache state, structural with both references,
including #22240 12-map partial control. Direct order oracle per
cache state 18,000 pair checks, 480 shuffled identity-stable sort
checks, nine whole-sort fallback tests (assumed Symbol, unknown
type, runtime class order), three opaque Add child sort checks.
Numeric classes, rational p/q order, held products, repeated factors,
identical and distinct keys. Existing fallback tests for unsupported
mapping/expr, evaluate/distribute false and constructor callback
included. F33l's baseline audit rerun includes its temporal retention
oracles. No full SymPy test suite.

## Profiling

First map untimed, clear session counters and SymPy caches, profile
twelve actual map calls. Exact total/primitive Basic function calls
printed even when not among the top 35 profiled functions.

### Reported partial

| Policy | Total calls | Primitive calls | Basic.compare | Basic.__hash__ | Native order sorts | Entries |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 165355 | 158310 | 6992 | 18470 | 0 | 0 |
| control | 162871 | 155826 | 6992 | 18470 | 0 | 0 |
| head | 141241 | 135271 | 2913 | 18470 | 12 | 930 |
| head2 | 132045 | 127251 | 337 | 18470 | 12 | 930 |
| shallow | 134593 | 128841 | 13 | 18470 | 12 | 930 |

### Tiny inner sums

| Policy | Total calls | Primitive calls | Basic.compare | Basic.__hash__ | Native order sorts | Entries |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 158516 | 152586 | 3089 | 21218 | 0 | 0 |
| control | 158516 | 152586 | 3089 | 21218 | 0 | 0 |
| head | 152938 | 147716 | 1673 | 21218 | 12 | 720 |
| head2 | 155818 | 150596 | 1673 | 21218 | 12 | 720 |
| shallow | 155098 | 149876 | 1673 | 21218 | 12 | 720 |

### Wide prefix control

| Policy | Total calls | Primitive calls | Basic.compare | Basic.__hash__ | Native order sorts | Entries |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 80767 | 77234 | 9312 | 8592 | 0 | 0 |
| control | 80769 | 77236 | 9312 | 8592 | 0 | 0 |
| head | 80769 | 77236 | 9312 | 8592 | 0 | 0 |
| head2 | 80769 | 77236 | 9312 | 8592 | 0 | 0 |
| shallow | 80769 | 77236 | 9312 | 8592 | 0 | 0 |

Actual adaptive -> head2: 6,992 -> 337 Basic.compare calls (95.2%
fewer), 165,355 -> 132,045 total calls (20.1% fewer), all 18,470
Basic hash calls unchanged. Control has same exact hash/compare counts
as actual F33l (minor profile call-total variation), so the effect
is not produced by changing the semantic traversal. Shallow removes
all but 13 compare calls but builds more keys; head2 has fewer total
calls than shallow. Sort-only time is a separate microbench on
prebuilt captured ordinary vectors, not a substitution speedup.
Tiny inner sums have fewer comparisons to avoid (3,089 -> 1,673);
no improvement claimed in the wide prefix path (same 9,312 compare
and 8,592 hash calls, zero native-order sorts).

## Timing

Diagnostic sort-only (31 medians, twelve real F33l input vectors,
930 entries, four passes per sample, medians per pass): actual
adaptive 3.2739, control 3.2327, head 1.8041, head2 1.0998,
shallow 1.4893 ms. Head2 is 2.98x actual K/J comparator time.
The sort benchmark reuses prebuilt ordinary terms; every sorted
vector was identity-identical to the actual comparator output.
This does not imply a 2.98x whole-substitution speedup.

Whole-map timings below include acquisition for cold and one untimed
first map for retained sessions, with caches cleared outside timing.
Rotate policy order on each repeat; assert structural agreement with
actual F33l and exact QQ equality for any relaxed public-subs
difference. All selected timed maps structural with F33l. Four distinct
partial/factored maps per sequence are exact QQ-equivalent to ordinary
subs rather than structurally identical; same for every policy. All
other selected workloads structurally match both references. Report elapsed medians in ms, rather than profiler times.

### Cold seven medians

| Workload | adaptive | control | head | head2 | shallow |
|---|---:|---:|---:|---:|---:|
| reported/partial/1 | 3.7599 | 4.4655 | 3.8745 | 4.7365 | 3.9655 |
| reported/partial/12 | 25.3130 | 27.4276 | 25.3636 | 24.5354 | 27.5950 |
| tiny/60/2/12 | 33.3984 | 28.1712 | 32.7689 | 34.0468 | 30.1527 |
| tiny/60/6/12 | 41.7198 | 38.3960 | 41.1203 | 42.6178 | 41.8722 |
| nested/500/12 | 14.2665 | 16.0415 | 11.5948 | 12.8944 | 13.7005 |
| cancel/500/12 | 11.4631 | 11.7244 | 9.5131 | 9.0217 | 9.3175 |
| pair/500/12 | 17.2838 | 15.6321 | 16.7633 | 16.4561 | 15.6228 |
| survive-sparse/500/12 | 6.6807 | 6.4379 | 6.4779 | 5.5231 | 6.7775 |
| partial/factored | 15.0727 | 14.5412 | 13.6369 | 11.8549 | 13.2942 |
| factor-width/8/24/12 | 12.0203 | 11.7821 | 15.4598 | 16.0019 | 12.5914 |
| factor-width/128/24/12 | 25.0341 | 23.0421 | 22.5117 | 21.2245 | 20.2304 |
| factor-tail/128/24/12 | 27.2490 | 33.3253 | 25.8803 | 31.0065 | 32.5642 |
| factor-changing/128/24/12 | 28.7777 | 34.6637 | 30.5545 | 34.2859 | 30.8700 |
| factor-dense/24/8/6 | 2.9531 | 3.5600 | 3.5305 | 3.7729 | 3.2674 |

### Retained seven medians

| Workload | adaptive | control | head | head2 | shallow |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 25.2895 | 23.0842 | 23.4862 | 24.3840 | 21.2810 |
| tiny/60/2/12 | 37.0818 | 35.2024 | 30.7681 | 31.3558 | 38.4874 |
| tiny/60/6/12 | 40.9545 | 51.5873 | 33.7158 | 45.4007 | 43.7975 |
| nested/500/12 | 2.7226 | 1.8172 | 2.3167 | 3.2733 | 3.0966 |
| cancel/500/12 | 0.6631 | 0.6625 | 0.5113 | 0.5113 | 0.5512 |
| pair/500/12 | 1.1923 | 1.3201 | 1.4380 | 0.9971 | 1.4110 |
| survive-sparse/500/12 | 1.1058 | 1.4857 | 1.0731 | 1.1606 | 0.9333 |
| partial/factored | 11.8115 | 12.5769 | 12.7326 | 10.9118 | 10.6877 |
| factor-width/8/24/12 | 8.9088 | 9.6673 | 9.1088 | 10.4423 | 10.7648 |
| factor-width/64/24/12 | 12.1631 | 12.1091 | 16.0539 | 12.3429 | 12.2815 |
| factor-width/128/24/12 | 13.3912 | 13.5757 | 17.5302 | 16.6209 | 12.9707 |
| factor-tail/128/24/12 | 15.9562 | 16.8437 | 18.8120 | 15.7245 | 15.5825 |
| factor-changing/128/24/12 | 22.2562 | 20.7093 | 18.7281 | 20.1847 | 22.6666 |
| factor-dense/24/8/6 | 2.3098 | 1.5386 | 1.5946 | 1.6378 | 2.4823 |

### Retained fifteen-median recheck

| Workload | adaptive | control | head2 | shallow |
|---|---:|---:|---:|---:|
| reported/partial/12 | 25.0377 | 25.2332 | 22.5202 | 24.0661 |
| tiny/60/2/12 | 24.4816 | 27.7975 | 26.2484 | 29.1253 |
| tiny/60/6/12 | 27.4488 | 29.7153 | 30.1997 | 28.7879 |
| partial/factored | 11.2314 | 10.8627 | 10.7345 | 11.3105 |
| factor-width/8/24/12 | 10.6063 | 9.4558 | 11.6104 | 10.0639 |
| factor-width/128/24/12 | 12.4209 | 12.2711 | 12.3111 | 12.4763 |
| factor-tail/128/24/12 | 18.7700 | 17.7666 | 17.6872 | 18.0514 |

Separate five-median retained controls:

| Workload | ordinary | xreplace | adaptive | control | head2 | shallow |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 854.9407 | 37.3663 | 18.6992 | — | 18.4379 | 16.7295 |
| reported/84/all | — | — | 22.1840 | 19.7962 | 25.7930 | 20.3403 |

Full 84 one-hot maps all structural agreement and strict path, with no
native order sorts. Timing variations there are not evidence for a
sort optimization (the strict implementation is unchanged). Public
partial comparison is ~46.4x ordinary for head2 and ~51.1x shallow;
first acquisition excluded, no claim of these gains on the full
original reporter's mapping sequence or arbitrary public subs.

## Memory

Prebuilt source, incremental retained/peak KiB; three medians after
same GC and cache clearing procedure as F33l, retained prefix census
unchanged. Temporary ordering keys are not retained.

| Workload | adaptive | control | head | head2 | shallow |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 134.26/447.09 | 134.26/445.56 | 134.27/453.11 | 134.23/461.33 | 134.21/541.03 |
| tiny/60/2/12 | 224.91/599.27 | 224.87/600.06 | 224.90/604.07 | 224.90/608.09 | 224.90/619.99 |
| tiny/60/6/12 | 439.21/938.97 | 439.20/938.07 | 439.23/935.76 | 439.23/928.85 | 439.23/939.33 |
| partial/factored | 16.39/164.27 | 16.40/165.11 | 16.40/166.00 | 16.40/167.09 | 16.40/184.46 |
| factor-width/8/24/12 | 87.12/281.10 | 87.12/281.80 | 87.16/283.76 | 87.16/285.33 | 87.16/317.20 |
| factor-width/128/24/12 | 354.12/565.47 | 354.13/565.90 | 354.13/565.90 | 354.13/565.90 | 354.13/565.90 |
| factor-tail/128/24/12 | 410.16/727.74 | 410.17/728.08 | 410.17/728.08 | 410.17/728.08 | 410.17/728.08 |

On #22240 partial, head2 peak 447.09 -> 461.33 KiB (+3.2%),
retained unchanged. Shallow peak 541.03 KiB (+21.0%) despite fewer
Basic.compare calls. Width8 shallow peak +12.8%; wide prefix control
unchanged apart from tiny bookkeeping variation. Select head2 as
the more economical isolated ordering strategy, not shallow merely
because it removes more comparisons.

## Longer paired CPU/elapsed recheck

15 interleaved rounds, five sequences per round, session retained
across those sequences and untimed warmup; clear global caches
outside both clocks between sequences. Measure wall and process CPU
time for the substitution only. Per-sequence medians and median paired
CPU ratios versus actual F33l adaptive (ratios need not equal the
ratio of independently computed medians). This is a distinct
long-lived retained-session workload, not cold execution.

| Workload | adaptive CPU ms | control | head2 | shallow | head2 paired CPU speedup | shallow paired CPU speedup |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 24.6895 | 25.3140 | 21.7191 | 23.0868 | 1.1006x | 1.1231x |
| tiny/60/2/12 | 26.9492 | 27.9693 | 26.1255 | 25.5915 | 1.0760x | 1.0671x |
| partial/factored | 12.9548 | 12.7087 | 12.0965 | 13.2633 | 0.9552x | 0.9767x |
| factor-width/8/24/12 | 10.9437 | 10.8772 | 11.3457 | 11.0467 | 0.9647x | 0.9852x |
| factor-width/128/24/12 | 14.0269 | 14.5316 | 15.1345 | 15.1152 | 0.9157x | 0.9910x |
| reported/84/all | 25.2834 | 23.0475 | 22.5426 | 24.2204 | 1.0531x | 0.9842x |

Reported partial wall medians 24.6989 -> 21.7327 ms head2 (1.14x),
CPU medians 24.6895 -> 21.7191; median paired CPU ratio 1.1006x.
Shallow wall 23.0975 and CPU median 23.0868, paired ratio 1.1231x.
Head2's smaller allocation and quicker isolated sort recommend it
despite comparable whole-map CPU time. Tiny-two inner sums paired
CPU ratio 1.0760x head2. Width8 and factored controls do not
show robust wins (paired head2 0.9647x and 0.9552x);
wide128 0.9157x even though it makes zero native order sorts and
has unchanged hash/compare counts. The strict 84-map control has
1.0531x despite its unchanged kernel. These fluctuations and the
different elapsed medians in earlier runs prohibit claims of
universal improvement or precise zero-overhead behavior. Host
runtime effects are material even with CPU-time measurement.
All paired maps structural vs actual F33l; same four exact
equivalence-only partial/factored maps as before (300 instances
per policy across 15*5 sequences). No new semantic differences.

## Decision and further work

An exact producer/consumer ordering projection gives a genuine
reduction in recursive comparison work without changing the ordinary
result, acquisition, math or the wide-prefix machinery. On mature
retained narrow work the end-to-end benefit is smaller than the sort
benchmark: around 10-14% on the #22240 partial maps in the longer
comparison, with roughly 3% extra peak memory. It is a candidate
only for dense, short product publication; do not claim the same
benefit for the original full-coverage one-hot workload, width8,
or arbitrary new expressions. The two-factor choice and width gates
are experimental, not tuned to a population of real callers, and no
real non-test caller census was newly measured at this stage.

F33n: look at what still has to be done after a producer has supplied
an already normalized exact key. The #22240 profile still contains
18,470 Basic.__hash__ calls, repeated add_contribution collections
and child materialization. Investigate a consumer's ability to
borrow/transfer an already coalesced contribution map, avoiding
repeated hashing/reinsertion only when its key certificates still
hold. Maintain exact collision/cancellation and shape-loss paths,
without broadened admission. This is a proposed direction, not an
established optimization.

## Reproduction

Run with same reconciled package, earlier scripts and F32x reported
expression. Core order verification and trace commands:

```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33l.py audit
PYTHONHASHSEED=1 python3.13 f33m.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33m.py audit
PYTHONHASHSEED=1 python3.13 f33m.py verify --n 600 --seed 3413
PYTHONHASHSEED=2 python3.13 f33m.py verify --n 600 --seed 6413
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33m.py verify --n 150 --seed 9413
PYTHONHASHSEED=2 python3.13 f33m.py wide --n 100 --seed 3413
PYTHONHASHSEED=2 python3.13 f33m.py dense --n 60 --seed 3413
PYTHONHASHSEED=1 python3.13 f33m.py profile --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33m.py profile --select tiny/60/2/12
PYTHONHASHSEED=1 python3.13 f33m.py profile --select factor-width/128/24/12
PYTHONHASHSEED=1 python3.13 f33m.py sort-only --reps 31 --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33m.py bench --reps 7 --select reported/partial/1 reported/partial/12 tiny/60/2/12 tiny/60/6/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 partial/factored factor-width/8/24/12 factor-width/128/24/12 factor-tail/128/24/12 factor-changing/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33m.py bench --warm --reps 7 --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 partial/factored factor-width/8/24/12 factor-width/64/24/12 factor-width/128/24/12 factor-tail/128/24/12 factor-changing/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33m.py bench --warm --reps 15 --modes adaptive control head2 shallow --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 partial/factored factor-width/8/24/12 factor-width/128/24/12 factor-tail/128/24/12
PYTHONHASHSEED=2 python3.13 f33m.py bench --warm --reps 5 --modes adaptive control head2 shallow --select reported/84/all
PYTHONHASHSEED=2 python3.13 f33m.py bench --warm --reps 5 --modes ordinary xreplace adaptive head2 shallow --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33m.py memory --reps 3 --modes adaptive control head head2 shallow --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 partial/factored factor-width/8/24/12 factor-width/128/24/12 factor-tail/128/24/12
PYTHONHASHSEED=2 python3.13 f33m.py cpu-bench --reps 15 --n 5 --modes adaptive control head2 shallow --select reported/partial/12 tiny/60/2/12 partial/factored factor-width/8/24/12 factor-width/128/24/12 reported/84/all
```
