# F33h — Inherit product certificates through receiver handoff

2026-12-19. AI-assisted GPT-6.2. Research only; no production SymPy
changes or new public API.

## Source and question

F33g committed and verified on smichr/sympy:morph
79c377a1d0cc0c54bd8d9bc6713bd114f461ee0b (13 exact added blobs).
Journal smichr/ChatGPT:main aafc042e183e821d92133587029809327943f309.
Continue on the exact reconciled SymPy 1.15.0.dev0+g842f2ae package
(subtree d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, Python 3.13.5,
same restoration as F33f/F33g). Reran actual F33g audit successfully.

F33g knew enough to construct local surviving products from their
coefficient and canonical factor tuple, but still established
distinctness/order at the ordinary-expression boundary. Can the
consumer borrow those facts from admission and producer, not
re-certify the whole factor tuple?

## Exact inherited proofs

Y.acquire already guarantees source factors in Basic.compare order
and exact distinct bases; admitted flat factors are plain Symbol or a
positive integer Pow of a plain Symbol. In this class order Symbol
precedes Pow, which precedes Add. Deleting a subset of flat factors
preserves canonical order and base distinctness. A rational child
collapse changes only the coefficient. A single surviving Add
(ordinary canonical Add or certified DeltaAdd) can be appended as a
tail: it is a distinct base from every admitted flat base, and remains
Add even when a DeltaAdd materializes. No second inspection is needed.

For multiple surviving Add factors, the flat prefix still preserves
the proof but the suffix may reorder or have equal bases after
substitution. Apply the exact F33g product normalizer to only this
suffix. If its bases are distinct, concatenate its sorted suffix to the
certified prefix; if not, ordinary Mul must handle that contribution.
This is a narrower proof obligation, not a change of mathematical
normal form. New factors from a collapsed child, uncertified ordinary
non-Add child results, or PendingMerge of unknown shape decline the
inherited certificate and follow F33g normalization. Zero/scalar and
lone-Add distribution/flatten obligations are unchanged. All modes
retain F33f memo cancellation proof and F33g sparse parent merge.

Implement proof metadata as private tuple subclasses FlatKey, AddKey
and AddTailKey with no additional instance fields and unchanged tuple
hash/equality. These are certificates at the experimental protocol
boundary, not new Expr classes. Source terms still use original
representation. Equal tuples may coalesce with uncertified keys; if
the surviving dict key lacks metadata, recognition is incomplete but
safe. F33f coalescing chooses an existing tuple, not a changed proof.
The certificate is scoped to each transformation, not a new retained
per-source index. Resolve only the known Add tail(s) when certified;
DeltaAdd is guaranteed to materialize as Add, asserted on consumption.
Check admitted class-order relation per partial run; if unexpected,
defer to ordinary subs. X.safe, source grammar, and full-coverage
strict path otherwise unchanged. We did not test arbitrary global
internal class-order mutation or extend assumptions/evaluation behavior.

Policies:
- merge and sparse: actual F33g policies, not simulated baselines.
- carry: inherit FlatKey or one-Add AddKey, use at nonflat boundary and
  resolution; keep F33g flat-map normalization.
- all: carry plus borrow the existing private map if every key is
  certified flat, otherwise use existing normalizer; a known Add key
  declines flat normalization immediately. Map may be consumed by
  popping its constant, since no other receiver owns it. Uncertified
  collapse still follows F33g/F33c. No permanent shared mutable map.
- tail: all plus AddTailKey for two or more Add factors. Check exactly
  the suffix at consumption; any duplicate must go to ordinary Mul.
  Some source factors are still visited to form the residual tuple;
  certificate reuse saves recertification, not all factor processing.

## Verification

Final two 600-set runs (6,200 maps per policy each), one 150-set
cache-disabled run (1,550 maps per policy); 41,850 structural matches
to actual F33g sparse across all three policies. Public ordinary subs
41,820 structurally identical; 30 exact QQ-polynomial-equivalent
relaxed differences (10 maps shared across policies), all unchanged
from F33g. Strict 1,824 and partial 12,126 maps per policy; no random
fallback. Source srepr unchanged. Focused audit: 356 maps per policy,
1,068 comparisons, both cache enabled and disabled, all exact structural
matches to F33g and ordinary subs. Explicit repeated-base, reordering,
nested collapse, negative/rational coeff, no/one/multiple Add suffix,
retained exact cancellation and hint/mapping/state/callback/source
fallback checks. Tuple metadata equality/hash tested and direct
multi-tail comparison/reordering and duplicate-base decline asserted.
Separate raw inherited product oracle: 3,000 flat subtuple checks and
3,000 single-Add tail checks with ordinary Mul; both cache states.
No full SymPy suite.

Random suite aggregate, per policy (designed mix, not population stats):
| Counter | carry | all | tail |
|---|---:|---:|---:|
| Borrowed product certificates | 14657 | 14657 | 15522 |
| Avoided full product factor checks | 22068 | 22068 | 22216 |
| Local product recertifications | 3237 | 3237 | 2372 |
| Borrowed flat maps | 0 | 21566 | 21566 |
| Borrowed flat entries | 0 | 23259 | 23259 |
| Add suffix proof requests | 0 | 0 | 865 |
| Add suffix factor bound | 0 | 0 | 1875 |

The multi-tail proof declines in the focused repeated-base audit;
random accepted AddTailKey requests do not establish all possible
duplicate/equal-tail cases.

## Performance

Same instrumented Python benchmark as F33g: full sequence median ms,
rotated order; cold includes fresh session and acquisition, retained
first map untimed plus clear SymPy cache and session counters before
timed maps. Verify each output structurally against F33g sparse and
exact ordinary subs (relaxed equivalence only if necessary; all timed
results here structural). Actual F33g merge/sparse on same interpreter
and same run; no cross-run subtraction or production speed claim.

factor-width/n/24/12: 24 parent products each sharing n plain outer
factors plus an additional independent outer symbol and one surviving
Add; all changed Add bodies survive. factor-tail/n/24/12: similar,
two surviving Add factors per product. Repeated 12 maps substitute a
with -1,0,1. Width n denotes the shared unchanged flat factors, not
all factors per product. Other workloads as F33g. Shape-collision and
cancel/pair controls include cases with no meaningful certificate gain.

### Cold, seed 1; five medians

| Workload | merge | sparse | carry | all | tail |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 23.3685 | 24.5299 | 21.8789 | 20.9390 | 20.1044 |
| tiny/60/2/12 | 21.6215 | 22.9482 | 21.0752 | 22.2926 | 25.6328 |
| tiny/60/6/12 | 31.3532 | 28.3708 | 28.1246 | 27.6009 | 30.6670 |
| nested/500/12 | 8.4777 | 8.0957 | 9.6052 | 9.8372 | 9.8353 |
| cancel/500/12 | 6.4654 | 7.2093 | 6.5073 | 6.9506 | 6.6133 |
| pair/500/12 | 12.8615 | 13.7756 | 12.8326 | 11.2583 | 11.9004 |
| shape-collision/60/12 | 18.6367 | 18.1381 | 17.5123 | 19.4330 | 18.9812 |
| survive-sparse/500/12 | 12.7202 | 4.1105 | 4.4183 | 4.2025 | 4.1092 |
| factor-width/8/24/12 | 10.7485 | 10.2511 | 8.6630 | 7.7767 | 8.0142 |
| factor-width/64/24/12 | 41.1960 | 39.2777 | 23.0987 | 21.0294 | 23.6143 |
| factor-tail/8/24/12 | 16.4179 | 15.9561 | 18.5223 | 17.8084 | 13.0979 |
| factor-tail/64/24/12 | 52.9231 | 49.5779 | 49.9456 | 50.9684 | 28.9498 |

### Retained, seed 2; five medians

| Workload | merge | sparse | carry | all | tail |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 21.8728 | 24.1070 | 19.8636 | 28.2776 | 19.5214 |
| tiny/60/2/12 | 19.8078 | 22.9255 | 21.8833 | 21.7057 | 19.9785 |
| tiny/60/6/12 | 24.0570 | 24.0283 | 21.8703 | 20.1545 | 21.2948 |
| nested/500/12 | 1.5354 | 1.8587 | 1.5020 | 1.4867 | 1.4347 |
| cancel/500/12 | 0.4199 | 0.3872 | 0.4356 | 0.4858 | 0.3851 |
| pair/500/12 | 0.7695 | 0.8567 | 0.7835 | 0.7566 | 0.7380 |
| shape-collision/60/12 | 17.3585 | 15.4668 | 15.9288 | 14.3926 | 14.5592 |
| survive-sparse/500/12 | 9.9298 | 0.7155 | 0.8849 | 0.7527 | 0.8379 |
| factor-width/8/24/12 | 10.3455 | 12.1432 | 10.5798 | 8.2184 | 7.9327 |
| factor-width/64/24/12 | 38.0955 | 38.5567 | 19.8698 | 18.4486 | 18.5189 |
| factor-width/128/24/12 | 68.6984 | 69.1976 | 31.4370 | 30.6520 | 31.2240 |
| factor-tail/8/24/12 | 13.8671 | 13.8777 | 13.5857 | 12.9845 | 11.1853 |
| factor-tail/64/24/12 | 43.5578 | 41.2687 | 44.2657 | 41.3257 | 22.2836 |
| factor-tail/128/24/12 | 71.3669 | 71.9190 | 73.0150 | 74.2065 | 35.0648 |

### Retained recheck, seed 2; nine medians

| Workload | sparse | carry | all | tail |
|---|---:|---:|---:|---:|
| reported/partial/12 | 20.8609 | 19.0286 | 17.6607 | 17.3424 |
| tiny/60/2/12 | 18.8949 | 17.6312 | 17.2690 | 16.0639 |
| factor-width/64/24/12 | 35.5016 | 18.9156 | 18.2835 | 18.1661 |
| factor-tail/64/24/12 | 41.4120 | 42.3879 | 41.5945 | 23.0675 |
| shape-collision/60/12 | 19.4922 | 17.7135 | 17.6144 | 17.2295 |

### Separate public comparison, retained, five medians, seed 2

| Workload | ordinary subs | xreplace | sparse | all | tail |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 806.5953 | 37.3834 | 20.9320 | 17.3114 | 18.9030 |

#22240 recheck 20.8609 -> 17.3424 ms tail, 1.20x and 16.9%
time reduction vs same-run actual F33g sparse. Cold 24.5299 -> 20.1044
ms, 1.22x. Initial five median retained run was noisy (all and tail
have identical counters/paths here but times 28.2776 vs 19.5214);
do not interpret small differences between those policies. Public
comparison 806.5953 -> 17.3114 ms (46.6x), xreplace 37.3834 ms
(2.16x); experimental initial acquisition excluded. Not a general
speedup claim for arbitrary subs or xreplace.

## Where work was avoided

#22240, twelve maps retained: 268 child Add deltas still materialized,
577 product certificates borrowed, 1,374 factor checks avoided at
ordinary boundary, 11 local recertifications for changed shape and 11
ordinary product requests. All/tail borrow 293 flat maps (265
entries in total; includes empty maps) and bypass 12 known
nonflat map normalizations. Unlike F33g, no new full key collection
for certified flat maps. Profile: actual F33g sparse 194,844 calls
(187,606 primitive) vs tail 147,220 (140,175 primitive), 24.4% fewer
calls. F33g 588 canonical_product invocations taking 10 ms profiled
cumulative, versus 577 borrowed and only 11 local recertifications.
Basic.compare count 7,982/6,992 total including recursive comparisons.
Not wall-clock proof; profiling overhead and run variability.

One surviving Add width 128: 288 inherited products, 37,440 whole
product factor checks avoided, 288 child Add publications as before.
Warm F33g sparse 69.1976 -> all 30.6520 ms (2.26x). Two surviving
Adds width 128: 288 tail proofs, 576 Add factors inspected (bound),
37,152 flat prefix factor checks avoided. 576 child delta
materializations unchanged. Warm F33g sparse 71.9190 -> tail 35.0648
ms (2.05x). Refreshed suffix is only two factors, irrespective of
prefix width, but residual construction/lookup, hashing, expression
publication and comparison still have width costs. All and carry
intentionally decline the multi-tail reuse, showing no comparable gain
on those workloads. The nine-median recheck at width 64 confirms
the single tail 35.5016 -> 18.1661 ms and multi-tail 41.4120 ->
23.0675 ms.

## Memory

Three medians, incremental retained/peak KiB, prebuilt source, GC and
cleared caches. Not total source or per-operation allocations.

| Workload | sparse | carry | all | tail |
|---|---:|---:|---:|---:|
| reported/partial/12 | 133.24/448.53 | 133.34/449.97 | 134.11/450.75 | 134.08/450.71 |
| tiny/60/2/12 | 223.70/599.84 | 224.71/607.73 | 224.75/607.77 | 224.73/607.75 |
| factor-width/64/24/12 | 195.55/387.04 | 195.77/388.13 | 196.54/388.80 | 196.54/388.80 |
| factor-tail/64/24/12 | 251.26/560.34 | 251.62/562.14 | 251.69/562.17 | 252.55/576.95 |
| survive-sparse/500/12 | 182.64/251.15 | 182.64/251.14 | 183.37/251.14 | 183.37/251.14 |

Small increases rather than memory improvement: #22240 peak 448.53
-> 450.71 KiB tail, retained 133.24 -> 134.08. Two-Add width 64
peak 560.34 -> 576.95; additional temporary suffix handling. No
persistent index of factor certificates was acquired. Counters and
other allocations included. Sparse 500-term all-survive case is
already efficient with F33g; certificate machinery makes little or no
positive difference there, and tiny no-collision/cancellation controls
can slow down. Do not install a universal speculative proof policy.

## Interpretation and next decision

The factor provenance was available at acquisition, so merely
deleting original factors should not force a new order/uniqueness
inquiry. When a child preserves type but changes identity, the
receiver asks only what uncertainty remains. For a distinct
unchanged flat prefix and multiple Add factors, the only new math
question is among the Add factors. The private tuple markers are a
convenient experimental representation, not a proposal for public
SymPy APIs or a universal runtime representation. Cost of tagged key
allocation and one-off suffix construction remains.

The next useful question is the width-dependent work still performed
*before* the certified contribution reaches publication. The term
walker revisits each outer flat factor to test whether the map
contains its base, even when only a child is affected. Investigate
borrowing the original flat prefix (or exact sparse edits to it) with
the aid of already available projection information, deciding only
on changed outer factors. Do not build a permanent auxiliary index
for every term unless a consumer demonstrably benefits. A whole
ordinary result tuple may still be needed; no claim of constant-time
publication. Also examine remaining Basic.compare and hashing costs
before considering further representation changes.

## Reproduction

Adjacent F32/F33 scripts and exact issue22240 expression; rebased
package as F33g. Run from the experiments directory.

```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33g.py audit
PYTHONHASHSEED=1 python3.13 f33h.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33h.py audit
PYTHONHASHSEED=1 python3.13 f33h.py verify --n 600 --seed 3381
PYTHONHASHSEED=2 python3.13 f33h.py verify --n 600 --seed 6381
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33h.py verify --n 150 --seed 9381
PYTHONHASHSEED=1 python3.13 f33h.py profile --select reported/partial/12 --modes sparse carry all tail
PYTHONHASHSEED=1 python3.13 f33h.py bench --reps 5 --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 nested/500/12 cancel/500/12 pair/500/12 shape-collision/60/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/64/24/12 factor-tail/8/24/12 factor-tail/64/24/12
PYTHONHASHSEED=2 python3.13 f33h.py bench --warm --reps 5 --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 nested/500/12 cancel/500/12 pair/500/12 shape-collision/60/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/64/24/12 factor-width/128/24/12 factor-tail/8/24/12 factor-tail/64/24/12 factor-tail/128/24/12
PYTHONHASHSEED=2 python3.13 f33h.py bench --warm --reps 9 --select reported/partial/12 tiny/60/2/12 factor-width/64/24/12 factor-tail/64/24/12 shape-collision/60/12 --modes sparse carry all tail
PYTHONHASHSEED=2 python3.13 f33h.py bench --warm --reps 5 --select reported/partial/12 --modes ordinary xreplace sparse all tail
PYTHONHASHSEED=1 python3.13 f33h.py memory --reps 3 --select reported/partial/12 tiny/60/2/12 factor-width/64/24/12 factor-tail/64/24/12 survive-sparse/500/12 --modes sparse carry all tail
```
