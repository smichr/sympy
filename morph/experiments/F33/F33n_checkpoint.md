# F33n — Owned normalized contribution maps; close the exploration

2026-12-20. AI-assisted GPT-6.2. Research only; no production SymPy
source or new public API. Chris requested F33n and then consolidation,
not further microexperiments.

## Provenance

Actual F33m head2 at smichr/sympy:morph
6554f7b930f3100a8cb80f32b4ada8288e4ec181, journal
smichr/ChatGPT:main 835b6a3be28be709bb5aaed4760588b796ab8406.
Same reconciled SymPy 1.15.0.dev0+g842f2ae, sympy/ tree
d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, Python 3.13.5.
The reference F33m audit is a byte-identical rerun of the published
F33m_audit.log (Git blob 7dc7e7d4236325d324918a346cfa79034a6001af).

## Experiment

After exact native key normalization and coalescence, a receiver must
not repeat collection without need. Two independent changes:

* **flat-own**: consume the private normalized flat contribution map
  (either the original privately owned temporary or a new normalized
  map). Look up the same retained exact source keys as before; adjust
  only colliding values and remove exact zero collisions after
  iteration. Preserve dictionary insertion order. Skip scanning
  altogether when nothing is retained, and avoid the helper for an
  empty map. Source bodies, source keys, prior child carriers and
  published expressions remain immutable. The pending relay copies
  incoming items into an immutable tuple, and DeltaAdd does likewise.
* **boundary-own**: inspect each already coalesced key using the same
  canonical-product proof as before. Transfer the original map only
  if every nonzero contribution keeps the identical dictionary key
  and there is no lone Add needing distribution. On the first changed
  spelling or ordinary-product fallback, copy only the previously
  certified prefix of entries in original order and use the existing
  exact collection and cancellation from that point. This avoids
  reinsertion (but not validation) of already established keys. It
  does not mutate a dictionary while iterating or assume equivalent
  but differently spelled products already have the same key.

Compare actual head2, copied control, each change independently,
and both. Strict kernel, admission, shape equality proof, F33k/l
retention, ordering, sparse publication and fallback unchanged.
No general ownership claim for arbitrary dictionary arguments; this
is a local lifetime contract. No attempted mutation of shared maps.

## Verification

600+600+150 random sets (last cache-disabled), 13,950 maps per policy:
55,800 comparisons structurally identical to actual F33m head2.
Wide 100 sets (713 maps), dense 60 sets (420 maps): another 4,532
structural comparisons, all structural against both references.
Total 60,332 structural vs F33m; 60,316 structural vs ordinary
subs and 16 exactly QQ-polynomial-equivalent relaxed differences
(four distinct maps across the two 600-set batches). Same existing
relaxed contract, not a newly introduced semantic discrepancy.
Original source srepr unchanged. Focused 453 maps x four policies,
1,812 structural comparisons against both references each cache state.
Includes existing strict/fallback tests, postprocessor/evaluate/distribute
checks and reported #22240 partial workload. No full SymPy test suite.

Direct ownership oracle, each cache state: stable boundary identity
test and 1,200 ordered-entry checks over heterogeneous maps (1,170
declined transfers, 30 complete transfers, 887 previously certified
prefix entries copied). Another 1,200 flat-owned identity and ordered
collision checks (3,643 exact collisions, 574 exact cancellations).
Mixed exact keys, distribution, large split keys, permutations,
constants, cancellations, unchanged source coefficients. The 100-term
handoff-wide and handoff-collision timing controls respectively replace
disjoint/overlapping symbolic terms in a nested Add, using -1, 2, 0,
2/3. These are synthetic stress controls, not real caller observations.

## Profile

First map untimed, clear counters/caches, then profile twelve maps.
Total Basic.__hash__ calls (including recursive calls):

| Workload | actual head2 | control | flat-own | boundary-own | both |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 18470 | 18470 | 18470 | 17052 | 17052 |
| handoff-wide/100/12 | 11057 | 11057 | 10157 | 11009 | 10109 |
| handoff-collision/100/12 | 8944 | 8944 | 9241 | 8908 | 9205 |
| factor-width/128/24/12 | 8592 | 8592 | 8400 | 8592 | 8400 |

Reported boundary transfers six maps (296 entries), copies only
20 prefix entries on the six declined transfers. Basic.compare
unchanged at 337. Total call counts 134529/132057/131764/129440/
129147 (head2/control/flat-own/boundary-own/both); compare to
control as well as actual head2 to isolate effects. Reported flat
path has no nonempty transferred maps. Wide handoff flat transfers
nine maps (900 untouched entries), avoiding 900 Basic hashes.
Collision control edits 900 entries; flat mutation instead increases
hash calls by 297. Width128 transfers 288 boundary entries but
their native key hashes were already cached; no Basic hash reduction
there. Reduced operations are not automatically a wall-time gain.

## Timing and memory

Cold five-repetition and retained seven-repetition elapsed medians,
with all maps verified. Host variability is material. The longer
paired retained comparison uses 11 rotated rounds of three 12-map
sequences per policy, with fresh session and initially warmed map
outside sample; clear global caches outside both clocks. The ratio
is the median of within-round CPU ratios, not a ratio of medians.

| Workload | head2 CPU ms | control | flat-own | boundary-own | both | paired flat / boundary / both ratios |
|---|---:|---:|---:|---:|---:|---|
| reported/partial/12 | 18.0081 | 20.1331 | 19.5592 | 18.6420 | 19.4487 | 0.9739 / 0.9411 / 0.9668 |
| handoff-wide/100/12 | 12.1197 | 11.9243 | 12.1063 | 12.2772 | 12.8197 | 0.9470 / 0.9797 / 0.9494 |
| handoff-collision/100/12 | 8.8466 | 8.9315 | 8.5430 | 8.8578 | 8.9437 | 0.9456 / 0.9361 / 0.9636 |
| factor-width/128/24/12 | 11.4393 | 11.3942 | 11.7188 | 10.8070 | 11.3680 | 0.9957 / 1.0659 / 0.9985 |

Reported cold head2/control/flat/boundary/both 19.1532/20.2736/
20.1258/22.0674/23.7413 ms. Seven-median retained 20.4968/
25.6447/21.4185/23.3132/18.5983 ms; the longer paired CPU
comparison does not confirm this apparent both-policy win.
Even the copied control shows a substantial apparent variation
despite same hash and comparison counts. All benchmark results
structural against actual F33m; the retained partial/factored
comparison has the known four QQ-equivalent maps per sequence
instead of structural ordinary equivalence. No novel discrepancy.
Incremental retained/peak KiB reported head2 134.29/461.59,
both 134.24/461.53: essentially unchanged. Wide handoff peak
381.93 -> 377.33; collision 360.27 -> 351.07; width128
565.90 -> 564.82. No retained state expansion; width128 has the
same 24 retained prefixes / 3,096 factors.

Decision: ownership is a useful lifetime contract but these concrete
optimizations are not compelling default performance patches.
Reported boundary removes 7.7% of Basic hashes, yet paired CPU is
not improved; the combined policy does not robustly win any of the
four cases. Boundary-only shows a modest 6.6% paired gain on width128,
not enough to justify keeping two separate pipelines. In F34 prefer
simpler direct transfer where naturally implied by single-owner
dataflow; archive these variants. Actual F33m head2 remains the
reference integration target. Stop experimentation here.

## Consolidation — close the F33 series

The goal is not to keep every optimization; it is to demonstrate one
coherent substitution engine with an explicit mathematical contract.
The F32/F33 archive is the experimental reference, not the production
module structure. The architecture is sufficiently established to stop
microexperiments. Do not start F33o or optimize another narrow counter.

**Keep as the first F34 kernel**

1. Ordinary expression acquisition into immutable mathematical bodies
   representing Add coefficient maps and Mul power/factor maps; shared
   source substructure and receiver-local projection of relevant rules.
   Index only on demand and bound retained state to the source/session.
2. Separate recognition, transformation and materialization. Establish
   admitted grammar and rule independence/ordering before transforming;
   never change ordinary ordered semantics to suit the representation.
   A receiver may hand off a different shape -- zero, number, factor,
   flat contribution, Add delta -- rather than force an intermediate
   expression. Preserve ordinary type transitions.
3. One exact native collect/merge (the Add.merge idea): sum coefficients,
   eliminate zero, handle retained collisions, materialize and order only
   at the receiver requiring an ordinary expression. Source-owned data
   is immutable; short-lived owned maps can be passed transparently.
   Sparse unchanged terms are borrowed, not rebuilt.
4. Lazy child deltas and exact producer certificates carried to the next
   consumer. Bounded local exact shape proofs are worthwhile where
   cancellation can be decided without publishing the child; no search
   for equivalent algebraic forms. On an unsupported or unproved
   transformation use the ordinary SymPy constructor or legacy subs,
   at the correct boundary. Never assume a certificate applies after
   a change in shape. Retain the strict full-coverage numerical route.
5. Ordinary construction is the contract at the public boundary,
   including assumptions, postprocessors, noncommutativity, evaluate/
   distribute state and existing asubs/psubs semantics. Relaxed
   QQ-equivalence of F32z/F33 partial results is an *experimental*
   property, not permission to silently change public subs structure.
   F34 must either establish public structural compatibility or
   explicitly fall back for those forms. Sequential coupled and
   simultaneous mappings have separate semantics, not an implicit
   optimization opportunity. No new public API to start.

**Isolate as optional optimizations, not requirements of the kernel**

- F33h exact inherited product/suffix certificates: keep general proof
  handoff, not duplicated mode-specific pipelines.
- F33i exact sparse seek/suffix grouping may be a small optional
  optimization for very wide source products; use a plain exact scan
  first in F34 if that simplifies the kernel. No seek memo.
- F33k split-prefix keys and F33l adaptive repeated-prefix retention
  showed real synthetic wide-product gains at a memory/complexity cost.
  Park them in the archive until F34 core and a realistic caller
  demonstrate the need. Do not maintain F33j tuple-compatible hash
  keys and F33k split keys in the same initial kernel.
- F33m head2 has a measured ~10% paired CPU benefit and ~3.2% peak
  allocation increase on the selected reported partial benchmark.
  Isolate as a small replaceable dense-ordering routine, with the
  ordinary comparator as baseline/fallback. Do not make the heuristic
  width thresholds part of the mathematical contract. Park shallow
  (larger peak allocation) and optional ordering alternatives.
- F33n ownership should be an explicit lifetime invariant. Simple
  whole-map transfer is desirable where already proved; do not add a
  complicated in-place collision/deletion implementation by default
  merely to avoid hashes, particularly for collision-heavy workloads.

**Remove from integration**

Experimental policies, copied session subclasses, nested imports
of prior F-numbers, duplicate merge/materialization code, exploratory
counters in hot paths, heuristic promotion trees, global interning
and persistent per-factor caches without a demonstrated consumer.
Retain useful instrumentation separately for tests and profiling.
Earlier scripts remain in the historical archive.

**F34: one independent integrated prototype, not production patches**

- One readable independent module importing SymPy and normal Python
  utilities, not the prior experimental modules. One session entry,
  minimal Body/Receiver/Contribution representation and one merge/
  materialize boundary; separate tests, benchmark and oracle.
- Preserve a single agreed public-equivalent contract and fall back
  explicitly whenever admission or shape proof is insufficient.
  Test ordered, unordered, simultaneous, coupled, noncommutative,
  assumptions, postprocessor, zero, cancellation and type-shift paths.
  Review against the current rebased asubs/psubs contracts.
- Compare against actual ordinary subs and F33m/F33n, not another new
  policy. Reuse the existing F32/F33 regression fixtures and exact
  counterexamples. The original #22240 expression and full 84 one-hot
  maps are distinct from the synthetic 12 partial maps of 42 of its
  84 coefficient symbols. Include both. Measure cold acquisition,
  retained session, single-map, repeated-map, fallback, memory and
  actual real non-test callers separately. An exact value oracle is
  useful for diagnosis, but it cannot grant public compatibility.
- First pass gate: tests for admitted and declined cases, no silent
  divergence, no production source edits, no required prior scripts,
  no proliferation of options. Establish useful speed on the original
  workloads and account for regressions; do not require preserving
  every synthetic microbenchmark win. If a removed optional technique
  is essential, justify it against this gate, not by another open-ended
  F33 series.

**F35: judge whether to integrate into SymPy**

Run core subs/asubs/psubs and broad SymPy tests, then representative
non-test usage (symbol-to-value, change of variables, repeated
coefficient replacement, coupled and unsupported patterns).
Compare public semantics and cold vs repeated timings on Chris's
Windows environment. Review maintainability and overhead. A successful
narrow optimization is not necessarily a universally faster subs.
F34 and F35 are proposed integration/evaluation deliverables, not
completed work in F33n. The F33 series is finished.


## Reproduction

Use the same reconciled package and historical F32/F33 scripts.
All seventeen final logs retained; trial logs excluded.

```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33m.py audit
PYTHONHASHSEED=1 python3.13 f33n.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33n.py audit
PYTHONHASHSEED=1 python3.13 f33n.py verify --n 600 --seed 3414
PYTHONHASHSEED=2 python3.13 f33n.py verify --n 600 --seed 6414
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33n.py verify --n 150 --seed 9414
PYTHONHASHSEED=2 python3.13 f33n.py wide --n 100 --seed 3414
PYTHONHASHSEED=2 python3.13 f33n.py dense --n 60 --seed 3414
for label in reported/partial/12 handoff-wide/100/12 handoff-collision/100/12 factor-width/128/24/12 nested/500/12; do
    PYTHONHASHSEED=1 python3.13 f33n.py profile --select "$label"
done
PYTHONHASHSEED=1 python3.13 f33n.py bench --reps 5 --select reported/partial/12 tiny/60/2/12 handoff-wide/100/12 handoff-collision/100/12 factor-width/128/24/12 cancel/500/12
PYTHONHASHSEED=2 python3.13 f33n.py bench --warm --reps 7 --select reported/partial/12 tiny/60/2/12 tiny/60/6/12 handoff-wide/100/12 handoff-collision/100/12 factor-width/128/24/12 factor-tail/128/24/12 nested/500/12 cancel/500/12 pair/500/12 partial/factored
PYTHONHASHSEED=2 python3.13 f33n.py cpu-bench --reps 11 --n 3 --modes head2 control boundary-own flat-own both --select reported/partial/12 handoff-wide/100/12 handoff-collision/100/12 factor-width/128/24/12
PYTHONHASHSEED=1 python3.13 f33n.py memory --reps 3 --select reported/partial/12 handoff-wide/100/12 handoff-collision/100/12 factor-width/128/24/12
```
