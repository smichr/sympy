# F33g — Surviving contributions at the ordinary publication boundary

2026-12-19. AI-assisted GPT-6.2. Research only; no production SymPy
changes or new API. Same strict/relaxed distinction as F33f.

## Baseline and question

Resumed from remote smichr/sympy:morph F33f commit
ee0afd21ea32b17d7242a01fdf4deb27ad6231a8. Restored all dependencies
by verified Git blob hashes. Restored the exact user-rebased package:
original ZIP 87e42ac83da64042ce86f08d241628fa738552d4, normalized
Windows text line endings and overlaid iterables.py and test_iterables.py
from 842f2ae23423c8b8421e012108689fb4e7f5a4e1. Verified sympy/ tree
d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, generated untracked
_version.py as in F33f. Python 3.13.5, SymPy 1.15.0.dev0+g842f2ae.
F33f audit rerun successfully. No change to prior experimental files.

F33f avoided construction of child results that cancel, but #22240
has 268 surviving changed Add bodies over twelve partial substitution
maps. Profiling actual F33d meet, F33e relay and F33f memo isolated
the ordinary boundary: the old merge kernel declined all nonflat
keys, so ordinary Mul construction followed by Add construction
reprocessed incoming and retained information. In the profile of memo,
12 conventional calls took 60 ms out of 100 ms instrumented time
(including 507 Mul.flatten calls and 12 Add.flatten calls). These
are profiled—not wall-clock benchmark—times.

## Receiver contract

A surviving changed contribution has a rational coefficient and tuple of
ordinary factors after F33e/F33f resolution. A local product certificate
accepts only canonical plain symbols, positive integer powers of plain
symbols, and already canonical ordinary Add factors from the admitted
source or receiver. All bases must be exactly distinct. Maintain
canonical factor order with Basic.compare; sort only when necessary;
decline ambiguous order. Nonzero coefficient remains separate. A
scaled lone Add must go through ordinary Mul distribution; a lone
Add must be flattened at the Add consumer. Repeated bases, opaque
new shapes and potentially noncanonical products go to ordinary Mul
for that changed contribution only. Decompose its ordinary result,
including any Add terms and scalar, into canonical term entries. Merge
identical coefficient-free factor tuples exactly; no mathematical
equivalence search. Publish a certified Mul with _from_args, and
canonical Add with _from_args after sorting or sparse insertion.
Ordinary normalization is still available; no use of evaluate(False).
F33f's admitted grammar, safe evaluation/postprocessor gate, complete
coverage path, equality certificates and pending-merge behavior remain
unchanged. At the former conventional boundary the new code still
returns an ordinary Expr, not a new deferred receiver or a different
handoff. Child Add materialization is unchanged.

Policies (actual old implementations run side by side):
- d: F33d meet.
- e: F33e relay.
- memo: F33f memo.
- emit: F33f memo + certified raw Mul creation at the old conventional
  boundary, still ordinary Add. Isolates the value of avoiding Mul.flatten.
- merge: emit surviving canonical terms only after exact term-key
  collection; scan retained original terms once, extracting entries
  and merging matching coefficients, preserve others by reference.
  No persistent index of new materialized keys.
- sparse: same as merge, but if a rare existing plain outer-base posting
  is available for every incoming key and summed posting length is less
  than the retained nonconstant term count, examine those postings.
  Exact full factor tuples decide equality; nested occurrences of a
  base are merely candidates. Otherwise scan retained terms as merge.
  Avoid candidate planning when incoming count is already at least
  retained count. Reuse E.publish's existing sparse/dense insertion
  logic; no additional cross-map storage. An incoming key with no plain
  witness declines the posting shortcut and remains complete via scan.

This is local proof of ordinary construction, not a new algebraic
normal form. Full structural equivalence against F33f is required.
No changes to public sequential or simultaneous subs.

## Verification

Two 600-set runs (6,200 maps per policy each), one 150-set cache-disabled
run (1,550 maps per policy), three policies = 41,850 exact structural
matches against actual F33f memo; 41,841 also structurally equal to
ordinary subs. Nine exact QQ-polynomial-equivalent relaxed differences
(three maps shared by three policies); matching F33f, not new structural
differences. Strict and fallback paths unchanged; source srepr checked.
Focused audit: 356 maps per policy (1,068 comparisons) each for
cache-enabled and disabled, all exact structural matches to F33f and
ordinary subs. Tests include negative/rational coefficients, reordered
keys, repeated bases, nested PendingMerge, Add flatten/distribution,
collapse, retained equal/cancel, no-collision, and explicit guard
fallbacks. Independent raw Mul oracle: 3,000 random factor tuples,
1,865 certified raw products compared structurally with ordinary Mul,
1,135 declines; includes 799 reorderings of accepted products.
Eight explicit hint/mapping/evaluation/callback fallbacks per policy,
plus four unsupported source cases, per audit. No full SymPy test suite.

## Timing

Six rotated medians in ms for full map sequence. Cold: fresh session
and cleared caches; retained: first map untimed, counters cleared,
SymPy cache cleared before timing all maps. Every timed result checked
against F33f memo and ordinary subs (QQ-equivalent relaxed difference
allowed only as above; here all were structurally identical).
All timing instrumented Python experiments; not a production speed
claim. For survive-sparse/n/12: one changed surviving coefficient Add
times u plus n untouched terms r_i*z and constant 1, repeat twelve
maps for a with values -1,0,1. Width refers to untouched nonconstant
terms, not changed child width.

### Cold, seed 1

| Workload | d | e | memo | emit | merge | sparse |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 32.2331 | 37.9255 | 33.2362 | 27.4887 | 22.7593 | 24.3691 |
| tiny/60/2/12 | 29.6146 | 32.0238 | 32.5672 | 28.3139 | 26.7399 | 26.4790 |
| tiny/60/6/12 | 33.9148 | 37.2566 | 38.2288 | 32.9661 | 29.7192 | 31.1185 |
| nested/500/12 | 14.0800 | 12.5037 | 10.8265 | 10.2711 | 9.7343 | 9.4124 |
| cancel/500/12 | 8.1518 | 6.8155 | 7.8787 | 9.0991 | 6.4578 | 6.5921 |
| relay-deep/500/12 | 15.7777 | 12.1545 | 11.7012 | 11.3476 | 12.0292 | 11.6993 |
| pair/500/12 | 15.7133 | 17.2182 | 13.6152 | 12.0276 | 12.9878 | 11.5927 |
| pair-different/500/12 | 17.5935 | 16.2286 | 19.1538 | 16.6499 | 16.1117 | 19.4094 |
| shape-collision/60/12 | 15.6365 | 20.1517 | 21.5115 | 19.3734 | 19.0459 | 19.9290 |
| survive-sparse/500/12 | 8.1870 | 8.1469 | 8.8700 | 9.8684 | 16.1608 | 4.6111 |

### Retained, seed 2

| Workload | d | e | memo | emit | merge | sparse |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 30.2899 | 28.8738 | 30.9514 | 30.5038 | 22.4387 | 25.0886 |
| tiny/60/2/12 | 22.1371 | 25.6646 | 24.7839 | 21.1291 | 19.8856 | 23.6937 |
| tiny/60/6/12 | 27.9882 | 31.3777 | 31.6858 | 26.7449 | 22.8127 | 23.3124 |
| nested/500/12 | 2.0142 | 2.1382 | 2.3052 | 2.0111 | 1.7821 | 1.9743 |
| cancel/500/12 | 1.5438 | 0.3800 | 0.3894 | 0.3874 | 0.3896 | 0.3664 |
| relay-deep/500/12 | 5.3404 | 0.8158 | 0.8934 | 1.0733 | 0.7941 | 0.8954 |
| pair/500/12 | 4.6342 | 4.3556 | 0.7723 | 0.7763 | 0.8292 | 0.7696 |
| pair-different/500/12 | 3.8523 | 4.2158 | 4.7336 | 4.5432 | 4.1448 | 4.9081 |
| shape-collision/60/12 | 15.1960 | 16.7611 | 18.7201 | 20.0168 | 19.6692 | 18.4133 |
| survive-sparse/100/12 | 1.1387 | 1.1977 | 1.2510 | 1.2295 | 2.6924 | 0.6772 |
| survive-sparse/500/12 | 4.3801 | 4.4849 | 4.6549 | 4.5669 | 9.8458 | 0.8176 |
| survive-sparse/2000/12 | 16.4265 | 20.7801 | 16.8537 | 17.6852 | 43.0476 | 1.1039 |

### Public comparison, separate retained run, seed 2

| Workload | ordinary subs | xreplace | d | memo | merge | sparse |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 893.1233 | 38.5779 | 28.6280 | 31.0887 | 22.9076 | 22.7003 |

#22240 retained merge: 30.9514 -> 22.4387 ms (1.38x), cold
33.2362 -> 22.7593 ms (1.46x). Both compared to actual memo, not
earlier timing runs. Separate public run: 893.1233 -> 22.7003 ms
(39.3x ordinary subs; 1.70x xreplace on this admitted workload,
not a general substitute for xreplace). This repeated-map comparison
excludes initial acquisition for experimental sessions only. The
full cold comparison against public subs was not measured.

## Work eliminated (12 maps, retained)

#22240: 268 child deltas still materialized, 979 borrowed child terms,
as before. Old boundary: 585 Mul build requests, 12 ordinary Add
publications. New merge: 577 exact product certificates, 11 ordinary
changed-product requests, 588 changed term survivors at 12 native
boundaries, 342 retained-key visits, no whole ordinary Add publication
at those boundaries. Counts are request counts, not exact constructor
cache misses. The cProfile log shows 261,763 calls in memo vs 192,312
in merge; distinct run, profiler overhead. The emit-only profile
reduces ordinary Mul.flatten calls from 507 to 48, but still has 12
ordinary Add.flatten calls.

Sparse: 500-wide cold 8.8700 -> 4.6111 ms; indiscriminate merge scan
16.1608 ms. Retained sparse width 100/500/2000: 0.6772/0.8176/1.1039 ms,
versus memo 1.2510/4.6549/16.8537 ms and scan merge
2.6924/9.8458/43.0476 ms. Across twelve maps 2,000-wide merge visits
24,012 retained entries; sparse examines twelve posting candidates
and borrows 24,004 term references (includes four child terms).
Publication still creates a whole output tuple; time and allocations
are not claimed independent of width. Source acquisition excluded for
retained runs. E.publish's binary insertion and slicing avoid parsing
or sorting all retained terms.

## Memory

Three medians incremental retained/peak KiB, prebuilt source,
GC and cleared caches. Includes other allocations, not total source
size. Timing not measured in tracemalloc runs.

| Workload | memo | merge | sparse |
|---|---:|---:|---:|
| reported/partial/12 | 133.21/699.09 | 133.24/447.88 | 133.22/447.85 |
| tiny/60/2/12 | 223.66/771.33 | 223.67/599.81 | 223.65/599.79 |
| pair/500/12 | 775.48/940.54 | 775.45/940.50 | 775.42/940.48 |
| survive-sparse/500/12 | 182.67/304.50 | 182.63/252.22 | 182.63/251.14 |
| shape-collision/60/12 | 181.88/636.16 | 181.90/557.70 | 181.90/557.70 |

#22240 peak 699.09 -> 447.88 KiB; retained allocation effectively
unchanged at 133.2 KiB. Avoiding the intermediate ordinary term
and coefficient-free Mul construction pays both time and peak memory.

## Interpretation and next decision

The receiver originally already knew most of the math, but the
ordinary constructor demanded it all over again. The gain here is
not from canceling more child bodies: it comes from transmitting a
canonical surviving contribution without discarding its factor/coeff
separation. This is a concrete consumer for the Add.merge idea:
merging exact keys need not be another flatten pass. Sparse posting
lookup further demonstrates why a consumer should not request the
whole retained sum just to locate one possible match.

Do not treat the full retained scan as a universally safe performance
policy. Shape-collision/60 remains slower than F33d meet and may
lose to memo (warm merge 19.67 vs memo 18.72 ms); equality speculation
and tiny result publication overhead remain. The separate emit/merge
runs are noisy (especially dense tiny controls); adaptive posting
policy is intentionally simple, not an empirically optimized threshold.
No plain witness, too many postings, or expensive child equality can
erase sparse gains. We still create ordinary Add child expressions and
hash/compare ordinary factors for surviving keys. Next question:
what exact already-certified parent product data could be transported
through the handoff so this local product certification need not
reinspect every factor, particularly when the original Mul order and
distinctness are preserved? Keep the sparse consumer and ordinary
fallback complete; do not weaken canonical guarantees or chase
speculative proof cutoffs.

## Reproduction

Use adjacent F32/F33 scripts and F32x_issue22240_expr.txt on the exact
rebased package tree documented above. Run from experiments directory.

```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33f.py audit
PYTHONHASHSEED=1 python3.13 f33g.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33g.py audit
PYTHONHASHSEED=1 python3.13 f33g.py verify --n 600 --seed 3371
PYTHONHASHSEED=2 python3.13 f33g.py verify --n 600 --seed 6371
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33g.py verify --n 150 --seed 9371
PYTHONHASHSEED=1 python3.13 f33g.py profile --select reported/partial/12 --modes d e memo emit merge sparse
PYTHONHASHSEED=1 python3.13 f33g.py bench --reps 6 --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 nested/500/12 cancel/500/12 relay-deep/500/12 pair/500/12 pair-different/500/12 shape-collision/60/12 survive-sparse/500/12
PYTHONHASHSEED=2 python3.13 f33g.py bench --reps 6 --warm --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 nested/500/12 cancel/500/12 relay-deep/500/12 pair/500/12 pair-different/500/12 shape-collision/60/12 survive-sparse/100/12 survive-sparse/500/12 survive-sparse/2000/12
PYTHONHASHSEED=2 python3.13 f33g.py bench --reps 6 --warm --select reported/partial/12 --modes ordinary xreplace d memo merge sparse
PYTHONHASHSEED=1 python3.13 f33g.py memory --reps 3 --select reported/partial/12 tiny/60/2/12 pair/500/12 survive-sparse/500/12 shape-collision/60/12 --modes memo merge sparse
```
