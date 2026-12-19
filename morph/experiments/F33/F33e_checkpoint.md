# F33e — Multi-term receiver handoff, publication on demand

2026-12-19. AI-assisted (GPT-6.2). Standalone research, no production
SymPy source or public API changes.
Predecessor F33d at d26701ad0d3c3919e65ae19982e6d70c8d919659.
Exact combined asubs+psubs archive 87e42ac83da64042ce86f08d241628fa738552d4,
Python 3.13.5 and synthetic version 1.15.0.dev0+g87e42ac. All previous
F32/F33 dependencies and the reported expression are adjacent files.

## Question

F33c hands off zero, scalar or single-term contributions natively.
If a changed child remains an Add, it materializes a sorted tuple and
ordinary Add before the parent can consume it. F33e asks whether it can
instead communicate a multi-term delta and whether a parent can relay
an unresolved merge of its own.

## Representation and controls

- d: actual F33d meet (receiver-local projection and retained-key lookup).
- eager: same arithmetic and publication divided into prepare/publish
  functions. Eagerly materialize exactly as before.
- lazy: after certified flat incoming merge, a multi-term nested result
  carries its source, removed positions, incoming coefficient/factor
  contributions and revised constant. Same sort/slice publication only
  if a surviving parent contribution requests an Expr.
- relay: additionally defer a nested parent merge that still contains
  unresolved factors. PendingMerge carries its node, changed positions,
  provisional contributions. It does not promise an Add or even a
  nonzero value. It can resolve to zero, scalar, singleton, existing
  ordinary expression or newly published expression.

The DeltaAdd and PendingMerge payloads are private and scoped to one map,
borrowing the immutable source and per-map receiver state. A lazily cached
ordinary representation is not a mathematical modification. These are
not public or persistent general-purpose native bodies.

Use object identity only as a *sufficient* equality certificate for the
same shared result. Exact duplicate provisional keys may merge/cancel
before any publication. Different carriers, or a carrier and an ordinary
Expr, may be equal. On the ordinary boundary, materialize only surviving
keys and re-coalesce keys using ordinary equality; replay scalar and
native Contribution handoff semantics when an unresolved receiver
collapses. An unknown result is not assumed nonzero: multiplying
provisional factors allows deferring that question, then zero is applied
at resolution. Existing term evaluation order is retained; delayed zero
recognition may do extra work on subsequent siblings. No cross-map
pending state, no new equality, hashing, power, distribution or
normalization rule. Strict complete path and all admission/fallback
guards unchanged. Relaxed partial contract is still experimental.

## Correctness

Final randomized runs: 600 expression sets each with seeds 3351/6351,
hash seeds 1/2, and 150 sets cache-disabled (seed 9351, hash seed 3).
For each of the three policies 11,640 map checks: all structurally
identical to actual F33d meet, 11,629 structural matches vs ordinary
subs and 11 exact QQ-polynomial-equivalent relaxed differences shared
by all policies. Total 34,920 structural comparisons against F33d;
34,887 structural matches and 33 exact-equivalent comparisons against
ordinary subs. 5,985 strict, 28,935 partial; no random fallback.

672 focused policy/map comparisons, with explicit unsafe input,
hint/evaluation/distribution/callback fallback checks per policy.
Additional assertions: shared-child cancellation avoids materialization;
independently equal child results and equal retained expression
reconcile correctly at ordinary equality boundary; multiple child
factors becoming equal; pending parent cancellation with multiple
ancestors; pending merge resolves to zero, scalar and singleton;
late-zero and five-parent relay discard. Source srepr unchanged in
randomized/focused checks. No full SymPy suite.

Aggregate counters across final random runs:
| Counter | lazy | relay |
|---|---:|---:|
| Deferred certified Add deltas | 10430 | 10430 |
| Materialized Add deltas | 10029 | 9655 |
| Never materialized Add deltas | 401 | 775 |
| Avoided retained term entries | 1084 | 2106 |
| Avoided incoming term entries | 406 | 779 |
| Pending merges created | 0 | 2654 |
| Pending merges resolved | 0 | 2280 |
| Pending merges never resolved | 0 | 374 |

These patterns intentionally include cancellation/relay cases; the counts
are not a claim about prevalence of such cases in general workloads.

## Benchmarks

Whole map sequence median milliseconds, rotated policy execution order,
cache cleared before each timed sequence. Cold fresh session; retained
first map untimed, session counters and SymPy caches cleared before
timing the full map sequence. Subsequent acquisition charged.
All results structurally verified against F33d and verified against
ordinary subs (or exact polynomial equivalence under relaxed policy).
The retained result includes session state but not the Python cache
from the first call. Instrumented timings, not production performance.

- cancel: two terms share one changed 1001-term child, outer scalars
  substitute to 1 and -1, leaving the retained constant-like symbol.
- survive: same with outer scalars both 1; mixed: half cancellation.
- relay-cancel/survive/mixed: add a receiver between the large child
  and outer cancellation/survival; relay-deep has five such parents.
- independent: two different child bodies converge to equal residual
  expressions, not recognized as equal by identity alone.
- retained-equal: changed child equals an unchanged retained Add factor.
- late-zero: later sum factor becomes zero after the changed multi-term
  child has been inspected.
- #22240 and other familiar F33d workloads serve as controls without
  intentional outer cancellation.


### Cold, 7 repetitions

| Workload | d | eager | lazy | relay | d publications | relay publications |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 27.109 | 28.043 | 28.485 | 27.953 | 280 | 280 |
| partial/factored | 9.289 | 9.401 | 9.566 | 9.755 | 36 | 36 |
| tiny/60/2/12 | 25.110 | 27.414 | 26.451 | 31.437 | 732 | 732 |
| tiny/60/6/12 | 41.972 | 37.142 | 38.260 | 38.264 | 732 | 732 |
| nested/500/12 | 9.286 | 9.264 | 8.600 | 9.383 | 24 | 24 |
| nested-shared/500/12 | 10.465 | 11.905 | 11.924 | 11.398 | 24 | 24 |
| nested-dense/100/12 | 13.925 | 13.838 | 14.086 | 14.402 | 24 | 24 |
| cancel/500/12 | 8.683 | 8.534 | 6.548 | 8.286 | 24 | 12 |
| survive/500/12 | 10.649 | 10.411 | 9.081 | 9.833 | 24 | 24 |
| mixed/500/12 | 9.875 | 11.148 | 8.873 | 10.031 | 24 | 18 |
| independent/40/6 | 2.002 | 2.215 | 2.382 | 2.288 | 18 | 18 |
| retained-equal/40/6 | 1.220 | 1.167 | 1.166 | 1.115 | 12 | 12 |
| late-zero/40/6 | 2.302 | 2.064 | 1.774 | 1.636 | 12 | 6 |
| relay-cancel/500/12 | 10.455 | 11.079 | 10.941 | 8.355 | 36 | 12 |
| relay-survive/500/12 | 10.608 | 11.113 | 12.315 | 11.217 | 36 | 36 |
| relay-deep/500/12 | 14.691 | 17.771 | 16.106 | 11.908 | 84 | 12 |
| relay-mixed/500/12 | 9.819 | 9.813 | 9.729 | 9.097 | 36 | 24 |

### Retained, 7 repetitions

| Workload | d | eager | lazy | relay | d publications | relay publications |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 30.697 | 28.272 | 31.244 | 32.514 | 280 | 280 |
| tiny/60/2/12 | 21.440 | 21.936 | 23.093 | 22.694 | 732 | 732 |
| nested/500/12 | 1.812 | 1.776 | 1.984 | 1.886 | 24 | 24 |
| cancel/500/12 | 1.554 | 1.679 | 0.410 | 0.362 | 24 | 12 |
| survive/500/12 | 2.045 | 1.919 | 2.102 | 2.036 | 24 | 24 |
| mixed/500/12 | 1.926 | 1.930 | 1.580 | 1.503 | 24 | 18 |
| relay-cancel/500/12 | 2.318 | 2.243 | 2.177 | 0.448 | 36 | 12 |
| relay-survive/500/12 | 2.591 | 2.667 | 2.871 | 2.925 | 36 | 36 |
| relay-deep/500/12 | 4.537 | 3.801 | 4.087 | 0.865 | 84 | 12 |
| relay-mixed/500/12 | 2.750 | 2.644 | 2.456 | 2.289 | 36 | 24 |
| late-zero/40/6 | 1.024 | 1.057 | 0.776 | 0.754 | 12 | 6 |

### Retained recheck, 11 repetitions, hash seed 2

| Workload | d | eager | lazy | relay | d publications | relay publications |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 27.325 | 27.712 | 28.179 | 29.747 | 280 | 280 |
| tiny/60/2/12 | 21.355 | 21.062 | 21.914 | 22.935 | 732 | 732 |
| cancel/500/12 | 1.658 | 1.632 | 0.373 | 0.384 | 24 | 12 |
| survive/500/12 | 2.388 | 2.298 | 2.455 | 2.407 | 24 | 24 |
| relay-cancel/500/12 | 2.443 | 2.147 | 2.883 | 0.515 | 36 | 12 |
| relay-survive/500/12 | 2.756 | 2.704 | 2.568 | 2.727 | 36 | 36 |
| relay-deep/500/12 | 3.732 | 3.912 | 3.765 | 0.728 | 84 | 12 |

Publication counts count calls to sparse merge publication and ordinary
sum publication, NOT all Expr allocations. A sum publication may return
a singleton. Counts from final repetition per workload.

Retained recheck: cancel 1.660 -> 0.380 ms; relay-cancel 2.44 -> 0.51;
relay-deep 3.73 -> 0.73. 12 deferred 1001-term child results, each with
998 retained nonconstant and one incoming term (plus constant), entirely
unmaterialized on cancel; relay-deep additionally discards 60 unresolved
parent merges. 84 -> 12 sum publication calls. Cold gains are smaller
because acquisition of original shape/postings is still paid. Mixed
cases discard exactly half of the deferred results. #22240 all 268
certified multi-term child deltas materialize (280 sum publication
calls total unchanged); retained recheck 27.32 -> 29.75 ms. Tiny
workload all 720 materialize (732 publications), 21.36 -> 22.94 ms.
Independent equal bodies and equality to retained ordinary terms still
force publication; identity is intentionally incomplete.

## Memory

Median incremental retained/peak allocations KiB, three tracemalloc
repetitions, prebuilt source, GC and cleared caches at end. These include
surviving allocations other than session structure, not total source
memory. State is retained between calls only as in F33d; pending bodies
are discarded at end of each call. Additional peak in surviving cases
is a real cost of storing provisional keys prior to reconciliation.

| Workload | d retained/peak | eager | lazy | relay |
|---|---:|---:|---:|---:|
| reported/partial/12 | 129.97/642.90 | 129.97/642.90 | 130.10/693.69 | 130.07/693.66 |
| tiny/60/2/12 | 219.33/609.96 | 219.28/609.91 | 219.41/778.84 | 219.38/778.81 |
| cancel/500/12 | 449.71/634.79 | 449.62/634.73 | 449.65/629.52 | 449.65/629.52 |
| relay-deep/500/12 | 873.80/1109.93 | 873.73/1109.89 | 873.76/1114.23 | 873.76/1045.95 |
| relay-survive/500/12 | 534.27/738.80 | 534.23/738.80 | 534.26/743.13 | 534.26/747.55 |

## Interpretation and next question

The architectural claim (a receiver need not publish an expression just
because its result changed) is supported. A shared provisional identity
can be enough for a parent to discard a contribution, and this propagates
transitively through nested pending merges (tested five intervening
receivers) in the admitted finite polynomial grammar. There is no claim that all receiver operations
are native, or that defaulting to relay is profitable: all-survive and
reported cases have extra copying/rehashing/peak memory, and independent
body equality still requires the ordinary boundary. Preserve the eager
control and the relay proof of concept, do not present it as a blanket
replacement. The next useful question is which facts a parent needs
*instead of* the ordinary expression: in particular exact equality of
distinct native Add bodies (possibly via demand-driven borrowed body
and sparse delta comparison), not merely shared identity. Avoid making a
full new index or representation on every carrier to support this test.

## Reproduction

In the directory containing these scripts, with the exact combined source
on PYTHONPATH (see F33b_checkpoint.md):
```sh
export PYTHONPATH=/path/to/r_base
PYTHONHASHSEED=1 python3.13 f33e.py audit
PYTHONHASHSEED=1 python3.13 f33e.py verify --n 600 --seed 3351
PYTHONHASHSEED=2 python3.13 f33e.py verify --n 600 --seed 6351
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33e.py verify --n 150 --seed 9351
PYTHONHASHSEED=1 python3.13 f33e.py bench --reps 7
PYTHONHASHSEED=1 python3.13 f33e.py bench --reps 7 --warm --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 survive/500/12 mixed/500/12 relay-cancel/500/12 relay-survive/500/12 relay-deep/500/12 relay-mixed/500/12 late-zero/40/6
PYTHONHASHSEED=1 python3.13 f33e.py memory --reps 3 --select reported/partial/12 tiny/60/2/12 cancel/500/12 relay-deep/500/12 relay-survive/500/12
PYTHONHASHSEED=2 python3.13 f33e.py bench --reps 11 --warm --select reported/partial/12 tiny/60/2/12 cancel/500/12 survive/500/12 relay-cancel/500/12 relay-survive/500/12 relay-deep/500/12
PYTHONHASHSEED=2 python3.13 f33e.py bench --reps 7 --warm --select cancel/100/6 cancel/500/6 cancel/2000/6 relay-deep/100/6 relay-deep/500/6 relay-deep/2000/6
```

## Width scaling

Retained session, six maps, 7 medians, hash seed 2. 2*n+1 original wide child terms including constant.

| Workload | d ms | eager ms | lazy ms | relay ms | avoided retained terms (relay) |
|---|---:|---:|---:|---:|---:|
| cancel/100/6 | 0.5675 | 0.5132 | 0.1748 | 0.1766 | 1188 |
| cancel/500/6 | 0.9453 | 0.8081 | 0.2328 | 0.2058 | 5988 |
| cancel/2000/6 | 2.2786 | 2.0936 | 0.2489 | 0.2563 | 23988 |
| relay-deep/100/6 | 1.5997 | 1.5886 | 1.6225 | 0.3449 | 1188 |
| relay-deep/500/6 | 2.1328 | 1.7414 | 2.2034 | 0.4396 | 5988 |
| relay-deep/2000/6 | 3.1588 | 3.1338 | 3.5614 | 0.4404 | 23988 |

These timings do not include original source/index acquisition. They support
removal of width-dependent publication work on this sparse cancellation
path; exact timings still vary across runs. No general asymptotic or
all-survive improvement is claimed.
