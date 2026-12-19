# F33d — Receiver-local projection and the economics of small sums

2026-12-19. Experimental work, AI-assisted (GPT-6.2); no production SymPy changes.
Predecessor: F33c at `f46c7ac6b7a50dbfd41832e8d0e9412d48369fbd`.
Baseline source: combined asubs+psubs snapshot `87e42ac83da64042ce86f08d241628fa738552d4`
with synthetic version file (1.15.0.dev0+g87e42ac), Python 3.13.5.
Use the adjacent F32/F33 scripts and exact F32x_issue22240_expr.txt.

## Question and design

F33c saves work when merging sparse changes within nested Adds, but each
encountered child acquires postings, and each global target is interrogated
against its postings map. For receivers much smaller than the substitution
map, that is the wrong side of the membership question. An index may also be
more expensive than direct inspection of very small leaf sums.

F33d retains F33c's merge_delta and conventional functions unchanged.
The Session.run method differs only in the root node factory. The strict
complete-coverage path, rejection/fallback, partial coverage semantics,
local nonflat normalization boundary and native singleton handoff remain.
No production API or new mathematical rules.

Policies:
- c: actual F33c handoff baseline.
- global: F33c-style posting lookup over all global keys; stats aggregated
  outside each key probe, to isolate instrumentation effects.
- meet: intersect target keys with the receiver's existing posting index,
  probing the smaller side; preserve affected positions and lookup memo
  when local keys are unchanged even if unrelated global keys change.
- scan: scan leaf terms' factor bases for target membership; collision
  lookup compares complete retained key tuples directly and memoizes
  positive and negative results. Nonleaf receivers use meet.
- small8 and small32: direct leaf inspection <= 8 and <= 32 terms,
  respectively, otherwise meet.
- defer: direct leaf inspection until observed projection and collision
  term visits reach twice the term count, then promote to postings; the
  F33b automatic coefficient-key index is still available after promotion.

Only leaves are eligible for scan: no hidden descendant support. Thresholds
are exploratory, not recommendations or proof of an optimal policy.
The defer work counter counts terms, not individual factors or equality
cost. Intersection probes are a conservative min(support size, target size)
bound, not exactly measured Python hash-table operations. All timings
include instrumentation, not a production implementation.

## Verification

Three randomized runs, 1100 expression sets, seven maps per expression,
six policies: 46,200 comparisons structurally identical to F33c. Versus
ordinary subs, 46,134 structural matches and 66 exact polynomial-equivalent
differences (11 distinct results shared across six policies), all confined
to the experimental relaxed partial route. Strict 14,310, partial 31,890.
No random fallback, source representation unchanged. Two cache-enabled
500-expression runs (seeds 3341/6341, hash seeds 1/2) and one 100-expression
cache-disabled run (seed 9341, hash seed 3). Focused audit covers 540
policy/map comparisons including rejection cases, eight explicit
hint/unsafe input/callback fallbacks per policy, and checks local view
reuse and actual adaptive promotion. No full SymPy suite.

## Measurements

Median elapsed milliseconds for the whole sequence, five repetitions,
rotated execution order. Cold: fresh sessions and cleared SymPy caches;
retained: first map executed untimed, counters and SymPy caches cleared,
then time all maps. Later acquisitions still charged. All outputs
checked against F33c structure and ordinary subs (exact equivalence
allowed only as in F33c).


Cold (ms)

| Workload | C | global | meet | scan | small8 | small32 | defer |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 35.35 | 36.70 | 33.57 | 36.21 | 31.26 | 30.17 | 35.66 |
| partial/factored | 9.96 | 9.43 | 10.78 | 10.45 | 9.68 | 10.19 | 9.04 |
| tiny/60/2/12 | 39.44 | 34.88 | 26.22 | 24.60 | 23.49 | 22.23 | 24.82 |
| tiny/60/6/12 | 64.85 | 60.75 | 37.86 | 44.26 | 42.75 | 47.03 | 40.74 |
| tiny-stable/60/2/12 | 35.28 | 32.39 | 20.50 | 21.64 | 20.85 | 20.85 | 21.33 |
| tiny-sparse/60/6/12 | 14.58 | 10.78 | 12.60 | 10.69 | 11.15 | 11.18 | 11.24 |
| tiny/60/6/1 | 8.00 | 9.15 | 7.47 | 7.81 | 7.13 | 6.58 | 6.63 |
| nested/500/12 | 10.77 | 9.73 | 9.81 | 13.49 | 9.90 | 9.44 | 9.64 |
| nested-shared/500/12 | 9.89 | 12.95 | 10.79 | 13.07 | 10.05 | 9.71 | 10.45 |
| nested-dense/100/12 | 14.09 | 13.32 | 13.40 | 16.00 | 12.65 | 13.49 | 13.09 |
| nested-collapse/100/12 | 5.40 | 6.60 | 6.84 | 8.26 | 6.99 | 6.07 | 6.21 |

Retained (ms)

| Workload | C | global | meet | scan | small8 | small32 | defer |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 29.62 | 30.92 | 32.16 | 29.57 | 33.24 | 31.14 | 34.20 |
| tiny/60/2/12 | 32.19 | 31.67 | 21.95 | 24.97 | 24.56 | 21.79 | 23.79 |
| tiny/60/6/12 | 43.54 | 37.04 | 30.61 | 32.65 | 33.46 | 39.16 | 28.76 |
| tiny-stable/60/2/12 | 31.29 | 26.13 | 17.62 | 18.09 | 18.37 | 18.34 | 19.24 |
| tiny-sparse/60/6/12 | 10.20 | 8.78 | 9.19 | 7.63 | 8.63 | 7.61 | 8.58 |
| nested/500/12 | 2.27 | 2.09 | 2.80 | 7.90 | 2.46 | 2.81 | 3.70 |
| nested-dense/100/12 | 11.78 | 11.87 | 12.10 | 11.94 | 11.45 | 11.55 | 11.33 |

Tiny workload: 60 coefficient sums, 5 or 13 terms per receiver, each map
targeting one coefficient symbol per selected receiver, with residual
variables untouched. Stable: the same local key in each child but an
irrelevant changing global key. Sparse: six selected children per map.
Nested/500 has a 1001-term leaf sum. The reported case is #22240 with
partial substitutions.

- 5-term tiny: global does 43,920 global key lookups; meet has at most
  3,600 intersection probes and 1,127 posting lookups, borrowing 313
  local views. Direct avoids 60 of 61 posting indexes (3600 projection
  term visits plus 1153 retained-key candidate visits).
- 13-term tiny: global again 43,920 key lookups; meet 9360 intersection
  probes bound, 1332 posting lookups. Direct has 9360 term visits plus
  2216 retained-key candidate visits; meet preferable in first timing.
- Stable tiny: global 44,652 key lookups; meet 3612 intersection probes
  bound, only 120 posting lookups, 671 local views reused.
- Reported #22240-derived partial workload: baseline 26 posting indexes,
  small8 10 and small32/scan 1; global 12,810 global lookups vs meet
  2644 intersection probes bound plus 1472 posting lookups. scan and
  small32 perform identical counted work, yet their times differ, making
  small time differences unreliable. The observed real-case wall-time
  benefit is modest and not uniformly present after first call.
- Wide sparse nested (retained): unlimited scan does 12,012 projection
  term visits and 3044 collision candidate visits (cold counts), while
  indexed policies read 24 affected postings; direct scan is not a
  general replacement for indexing.
- defer promotes all 60 tiny nodes in dense 12-map cases, even though
  direct is adequate for five-term children; it can avoid acquisition
  on one-call workloads. This simple budget does not consistently win.

Memory (three medians, incremental tracemalloc KiB retained/peak with prebuilt
source, caches cleared and GC after use): 5-term workload C 205.66/592.69,
meet 219.26/609.88, small8 167.43/582.17, small32 167.41/582.15,
defer 217.72/609.66. Reported C 116.11/631.05, small32 100.62/634.45.
Memory measure includes other surviving allocations and not the source
object's total memory. Avoid claiming general memory reductions.

## Interpretation

Adopt receiver-local intersection and local-key view reuse as the
reference projection for the next experiment. No universal small-sum
cutoff is supported; preserve direct leaf inspection as an experimental
alternative, especially one-use and narrow receivers. The observed-work
promotion rule is not yet justified as a default.

The bigger inquiry remains how a multi-term child can communicate a
mathematical change without publishing an ordinary Add (and forcing its
parent to reacquire or sort/hash the result) until the consumer actually
needs one. That is separate from further threshold tuning.

Cold recheck (11 medians, hash seed 2, ms)

| Workload | C | global | meet | scan | small8 | small32 | defer |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 36.08 | 32.78 | 32.07 | 32.53 | 33.75 | 32.27 | 36.89 |
| tiny/60/2/12 | 43.20 | 45.29 | 31.20 | 34.28 | 35.22 | 31.46 | 31.24 |
| tiny/60/6/12 | 52.44 | 44.74 | 41.13 | 39.79 | 43.47 | 40.14 | 44.10 |
| tiny-stable/60/2/12 | 38.98 | 35.70 | 23.30 | 23.79 | 25.04 | 25.80 | 27.59 |
| nested/500/12 | 8.85 | 9.88 | 9.61 | 12.11 | 10.13 | 10.29 | 10.02 |

The second run confirms local projection's advantage on broad-key tiny
receivers, but narrows the apparent differences between direct and indexed
policy. In particular, the best 13-term policy changes between runs;
the wide case favors actual F33c over extra projection machinery in the
recheck. The #22240 workload's small improvement is not a breakthrough.

## Reproduction

From the directory of these scripts, using the exact combined baseline on
PYTHONPATH (see F33b_checkpoint.md):
```sh
export PYTHONPATH=/path/to/r_base
PYTHONHASHSEED=1 python3.13 f33d.py audit
PYTHONHASHSEED=1 python3.13 f33d.py verify --n 500 --seed 3341
PYTHONHASHSEED=2 python3.13 f33d.py verify --n 500 --seed 6341
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33d.py verify --n 100 --seed 9341
PYTHONHASHSEED=1 python3.13 f33d.py bench --reps 5
PYTHONHASHSEED=1 python3.13 f33d.py bench --reps 5 --warm --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 tiny-stable/60/2/12 tiny-sparse/60/6/12 nested/500/12 nested-dense/100/12
PYTHONHASHSEED=1 python3.13 f33d.py memory --reps 3 --select reported/partial/12 tiny/60/2/12 nested/500/12 --modes c meet small8 small32 defer
PYTHONHASHSEED=2 python3.13 f33d.py bench --reps 11 --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 tiny-stable/60/2/12 nested/500/12
```
