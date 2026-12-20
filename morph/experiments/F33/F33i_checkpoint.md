# F33i — Seek only changed outer factors; inherit grouping signatures

2026-12-19. AI-assisted GPT-6.2. Research only, no production SymPy
changes or new public API.

## Source and question

Continue directly from the actual F33h tail policy (source SHA256
467fe0ca6f20a38f65260e25c54afa8785e8f7e289f102dfa9ef67b109251f7a).
F33g remote parent 79c377a1d0cc0c54bd8d9bc6713bd114f461ee0b.
Exact reconciled SymPy 1.15.0.dev0+g842f2ae, subtree
d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, Python 3.13.5.
Reran the actual F33h focused audit. F33h inherited canonical product
proofs but still walked the entire admitted outer factor prefix. Also
F33f's coalescer still inspected every prefix factor to recognize a
possible pending Add. Can the known source structure save both walks?

## Policies

- tail: actual F33h baseline.
- splice: replace source Add-factor discovery by the already certified
  last len(t.sums) source arguments.
- seek: splice plus sparse outer edits. Admitted factors are two ordered
  runs: distinct default-assumption plain Symbols, then positive integer
  Pow of those Symbols (exponent >=2). The class-order guard and acquisition
  imply the source prefix is ordered this way; in each run comparison is
  by name of the base. Binary seek for split then each exact projected key
  in both runs, checking found base equality. Local projection includes
  nested targets and is a necessary superset of outer hits. Apply only
  those rational values raised to the admitted exponents; zero short
  circuits. Copy unaffected source arg slices in C rather than walk each
  base in Python. Exact sorted hit positions allow edits without rebuilding
  the flat factors. Use the existing scan when the conservative comparison
  bound (2*len(local_keys)+1)*width.bit_length() >= width. This is a
  heuristic for cheaper probes, not a theorem about wall time. No
  persistent acquired factor index. Whole tuple copy still O(width).
- seek-memo: optionally retain only hit-position tuples per affected
  source term and current local projection. Clear upon local-key change;
  irrelevant global changes may reuse. No retained residual factor tuple
  or full factor index. Deliberately separate policy to measure cost
  of remembering vs rediscovering.
- suffix: seek without memo plus F33h private proof marker reuse in
  F33f exact shape grouping. FlatKey skips signature computation; AddKey
  needs only the final Add shape; AddTailKey examines only its Add suffix.
  Exact original F33f skeleton spelling, so keys with and without tags
  can still share a bucket. Borrow flat factor references by slices.
  Pending-count representative preference uses known verified suffix;
  all comparisons, exact source-difference proofs, blocked bucket policy,
  and cancellation unchanged. Uncertified keys continue ordinary checks.

Source admission, strict path, ordinary fallback, F33h product
certification, and exact pending merge unchanged. No altered math
normal form or public API. A seek comparison bound counts binary probes
only, not equality checks, copying or other work; avoided linear factor
probe bound includes zero short circuit upper bounds. Counter values are
instrumentation, not a complete cost model.

## Verification

Two 600-set random runs and 150-set cache-disabled run: 6,200 + 6,200 +
1,550 maps per policy, totaling 55,800 structural matches to F33h tail
across four new policies. Of these, 55,784 structural vs public ordinary
subs and 16 exact QQ-polynomial-equivalent relaxed differences (four
distinct maps); the reference F33h behavior agrees structurally in every
case. Per policy 1,822 strict and 12,128 partial maps. No random
fallback. Source srepr unchanged. Additional 80 wide-product sets:
570 maps per policy, 2,280 exact structural matches both references,
including mixed plain and powered bases, absent targets, changing
target positions, zero/rational values, dense fallback. Focused audit:
403 maps per policy, 1,612 comparisons in each cache enabled/disabled
audit, all exact structural matches to both references. Explicit fallback
checks. Direct oracle: 1,000 seek checks, 32,776 found positions,
3,000 certified vs ordinary signature checks each cache state.
No full SymPy test suite.

## Performance

Full time of map sequence in ms, same-invocation actual F33h tail
vs policies, rotated order. Cold includes acquisition. Retained: first
map untimed, reset counters/cache before timed maps. Correctness checked
against baseline and public ordinary subs; exact structural unless
explicitly logged as relaxed QQ-equivalent. All timed maps structural.
Factor-width/n/24/12 and factor-tail/n/24/12 have 24 products with n
shared flat factors, an independent outer symbol, and one/two changed
surviving Add factors. Factor-edit includes a repeated outer target;
factor-changing selects different outer targets across maps (including
powered factors). Dense control exercises the linear-scan gate.

### Cold, seed 1, five medians

| Workload | tail | splice | seek | seek-memo | suffix |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 20.4358 | 21.3462 | 21.6480 | 21.8845 | 20.9901 |
| tiny/60/2/12 | 22.8916 | 28.5381 | 22.5129 | 25.0550 | 24.6594 |
| nested/500/12 | 9.2291 | 9.4841 | 9.8131 | 10.0923 | 9.4286 |
| cancel/500/12 | 7.1072 | 9.1668 | 7.9900 | 6.4742 | 7.5862 |
| pair/500/12 | 13.4618 | 12.9115 | 12.0609 | 12.3360 | 12.8599 |
| survive-sparse/500/12 | 4.7064 | 5.1740 | 4.7022 | 5.0303 | 4.7072 |
| factor-width/8/24/12 | 8.3357 | 8.7703 | 8.3772 | 8.6838 | 7.8824 |
| factor-width/128/24/12 | 41.9411 | 42.3185 | 39.0209 | 41.2820 | 29.9235 |
| factor-tail/128/24/12 | 46.3674 | 47.6868 | 43.0877 | 40.6501 | 36.3904 |
| factor-edit/128/24/12 | 45.6503 | 41.7738 | 41.5974 | 38.5545 | 35.9097 |
| factor-changing/128/24/12 | 44.2264 | 53.0723 | 46.9925 | 40.4484 | 33.8963 |
| factor-dense/24/8/6 | 2.5767 | 2.1728 | 2.1055 | 2.2572 | 2.1721 |

### Retained, seed 2, five medians

| Workload | tail | splice | seek | seek-memo | suffix |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 18.6832 | 16.8830 | 17.1454 | 19.1047 | 16.2555 |
| tiny/60/2/12 | 20.4119 | 18.1493 | 21.1925 | 19.9862 | 17.9857 |
| nested/500/12 | 1.5150 | 1.5335 | 1.5473 | 1.5761 | 1.4929 |
| cancel/500/12 | 0.4172 | 0.4757 | 0.4110 | 0.4465 | 0.3916 |
| pair/500/12 | 0.7148 | 0.7419 | 0.8299 | 0.7826 | 0.8306 |
| survive-sparse/500/12 | 0.6993 | 0.7184 | 0.6909 | 0.7698 | 0.7131 |
| factor-width/8/24/12 | 8.0035 | 8.4741 | 8.9930 | 9.7870 | 7.9688 |
| factor-width/64/24/12 | 17.1922 | 17.3105 | 16.7463 | 15.6406 | 17.6402 |
| factor-width/128/24/12 | 33.7948 | 30.5792 | 32.2920 | 28.5489 | 22.8787 |
| factor-width/256/24/12 | 68.9435 | 57.0850 | 50.4524 | 48.7496 | 40.0653 |
| factor-tail/128/24/12 | 35.8683 | 35.0874 | 34.4213 | 31.2928 | 29.5602 |
| factor-tail/256/24/12 | 61.9748 | 66.0618 | 70.9059 | 53.9213 | 50.2142 |
| factor-edit/128/24/12 | 35.7932 | 35.6012 | 35.6049 | 29.5075 | 25.2198 |
| factor-changing/128/24/12 | 34.9837 | 33.3428 | 30.3704 | 31.2327 | 25.5923 |
| factor-dense/24/8/6 | 1.2219 | 1.2743 | 1.2238 | 1.2101 | 1.2875 |

### Retained recheck, seed 2, nine medians

| Workload | tail | seek | seek-memo | suffix |
|---|---:|---:|---:|---:|
| reported/partial/12 | 17.9263 | 19.7997 | 19.2603 | 17.7853 |
| tiny/60/2/12 | 24.8550 | 22.6222 | 21.8336 | 19.4525 |
| factor-width/128/24/12 | 32.0516 | 28.3567 | 29.9895 | 26.7752 |
| factor-tail/128/24/12 | 39.2393 | 34.6128 | 33.3779 | 28.3378 |
| factor-edit/128/24/12 | 39.0182 | 30.7736 | 30.7015 | 26.9694 |
| factor-changing/128/24/12 | 32.6575 | 29.9121 | 34.1624 | 25.8272 |
| factor-dense/24/8/6 | 1.8194 | 1.6365 | 1.5145 | 1.6879 |

### Separate retained public comparison, seed 2, five medians

| Workload | ordinary | xreplace | tail | seek | suffix |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 813.2488 | 34.8993 | 18.9120 | 17.1573 | 18.0504 |

## Interpretation

Width 128 unchanged outer prefix: cold 41.9411 -> 29.9235 ms
(1.40x), retained recheck 32.0516 -> 26.7752 (1.20x). Recheck
two-Add tail 39.2393 -> 28.3378 (1.38x); repeated outer edit
39.0182 -> 26.9694 (1.45x); changing targets 32.6575 -> 25.8272
(1.26x). Five-median retained width 256 one-tail 68.9435 ->
40.0653 (1.72x); width 64 and smaller gains less consistent.
#22240 recheck 17.9263 -> 17.7853 ms essentially tied; cold
20.4358 -> 20.9901 slightly worse. Public comparison retains
first acquisition exclusion: 813.2488 ms ordinary, 34.8993
xreplace, 18.0504 suffix (45.1x ordinary, 1.93x xreplace).
No universal speedup claim. Small controls show overhead/noise,
and no evidence for applying seek indiscriminately.

For retained width 128 one-tail, 288 sparse requests replace at most
37,152 linear probes with a bound of 6,912 binary probes; 37,152
flat references copied and 37,152 signature prefix factors not
individually inspected. Width 256: 74,016 vs 7,776 probes bound.
Repeated edit width 128: 288 outer edits, 36,864 flat references
copied, 11,520 probe bound. Memo borrows all 288 hit-position plans
after acquisition on stable local projection. Changing-target case:
264 old plans discarded and rebuilt, 24 borrowed, 10,560 vs 11,520
probe bound (memo vs no memo), with no reliable timing advantage.
Retain suffix (no memo) as the next experimental baseline.

Wide profile: actual tail 704,225 calls (667,104 primitive),
seek 603,434, seek-memo 596,821, suffix 416,235 (379,114 primitive).
Suffix signature cProfile cumulative 1 ms vs original skeleton 20 ms,
and add_contribution still 34 ms cumulative, 300,480 Basic.__hash__
calls including recursive calls (tail 337,632); Basic.compare
36,084 calls (480 primitive) unchanged, 14 ms cumulative. This
is instrumented profiling, not wall-clock proof. Reported case:
149,704 -> 148,267 calls, same 6,992 Basic.compare calls, no sparse
seek under width gate. Remaining width-dependent costs are hashing
of repeated factor tuples and canonical comparison (including long
common prefixes), plus copying/publishing whole arg tuples. F33j
could test exact prefix participation in hash/compare with borrowed
immutable keys, without introducing permanent general-purpose indexes
or admitting wider semantics. Hash equality alone is not exact identity.

## Memory

Three medians, incremental retained/peak KiB, prebuilt source,
GC/cleared caches. Includes counters, not total source memory or
per-operation allocations.

| Workload | tail | splice | seek | seek-memo | suffix |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 134.13/451.02 | 134.20/451.11 | 134.17/451.08 | 134.34/451.25 | 134.18/447.32 |
| factor-width/128/24/12 | 323.64/579.63 | 323.63/575.23 | 323.80/573.19 | 325.14/574.52 | 323.84/568.94 |
| factor-edit/128/24/12 | 323.61/576.17 | 323.62/571.08 | 323.80/571.46 | 326.27/571.29 | 323.84/569.96 |
| factor-changing/128/24/12 | 323.65/575.57 | 323.68/569.60 | 323.87/570.70 | 326.39/571.74 | 323.90/570.41 |
| factor-tail/128/24/12 | 379.56/740.47 | 379.62/740.98 | 379.81/741.07 | 381.34/742.60 | 379.84/743.06 |

Suffix peak slight decrease on one-tail (579.63 -> 568.94 KiB)
and small increase two-tail (740.47 -> 743.06 KiB). Retained nearly
unchanged, memo adds 1.5–2.8 KiB at width 128. These are small effects,
not a memory optimization.

## Reproduction

Adjacent F32/F33 scripts, exact issue22240 expression and the
reconciled package as F33h. From experiments directory:

```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33h.py audit
PYTHONHASHSEED=1 python3.13 f33i.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33i.py audit
PYTHONHASHSEED=1 python3.13 f33i.py verify --n 600 --seed 3391
PYTHONHASHSEED=2 python3.13 f33i.py verify --n 600 --seed 6391
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33i.py verify --n 150 --seed 9391
PYTHONHASHSEED=2 python3.13 f33i.py wide --n 80 --seed 3390
PYTHONHASHSEED=1 python3.13 f33i.py profile --select reported/partial/12 --modes tail splice seek seek-memo suffix
PYTHONHASHSEED=1 python3.13 f33i.py profile --select factor-width/128/24/12 --modes tail splice seek seek-memo suffix
PYTHONHASHSEED=1 python3.13 f33i.py bench --reps 5 --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33i.py bench --warm --reps 5 --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/64/24/12 factor-width/128/24/12 factor-width/256/24/12 factor-tail/128/24/12 factor-tail/256/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33i.py bench --warm --reps 9 --modes tail seek seek-memo suffix --select reported/partial/12 tiny/60/2/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33i.py bench --warm --reps 5 --modes ordinary xreplace tail seek suffix --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33i.py memory --reps 3 --modes tail splice seek seek-memo suffix --select reported/partial/12 factor-width/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-tail/128/24/12
```
