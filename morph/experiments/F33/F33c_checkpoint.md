# MORPH F33c — Local delta merge in nested coefficient sums

2026-12-19; private research prototype, AI-assisted (GPT-6.2).
Baseline combined asubs+psubs archive 87e42ac83da64042ce86f08d241628fa738552d4,
using synthetic source archive version metadata 1.15.0.dev0+g87e42ac.
CPython 3.13.5. No production SymPy code or public substitution semantics
changed. No new API.

## Question and method

F33b used existing symbol postings to find collisions against retained root
terms; sparse direct publication avoided flattening every unchanged term.
F33c applies the idea to partially evaluated nested Add coefficient factors
in the F32z relaxed rational-polynomial experiment.

Each encountered nested sum has an immutable Y.Body and a consumer-owned
Node, with lazy symbol postings on first projection, one retained target
view, per-view lookup memo, and the F33b adaptive flat-key index. Shared child
results memoized by body identity for one map. Same source, new maps; not
successive ordered substitution or a general recursive state engine.

Three controls: project (visit projected positions, ordinary Add publication),
merge (flat changed contributions merge locally, borrow untouched slices
or sort dense result), handoff (zero, scalar, flat singleton relay native
Contribution; retained singleton borrowed). Shared F32z strict complete
path deliberately unchanged across controls. Incomplete coverage still
experimental, exact rational polynomial grammar only. Newly changed keys with
nonflat factors rejected to local ordinary publication *before* speculative
normalization. Simple flat-but-unsorted/repeated factors use ordinary Mul
normalization of the changed term, then verify flat canonical key. Root or
nested nonflat boundary uses conventional F32z emit/Add; no unrelated child
state lost. The returned multi-term Add still needs an immutable argument
tuple and ordinary expression for the parent, which may itself perform more
work; no general native-body equality, hash, or multi-term handoff claim.

Prior F33b auto budget promotes after cumulative candidate visits reach
body length; no new threshold tuning. No global evaluate/distribute changes.
Unsupported original inputs, patterns, values, hints, held/custom/scope cases
fall back to ordinary subs. No full suite run, no production integration.

## Verification

Final seeds: RNG 3331 with PYTHONHASHSEED=1 (500 expressions),
RNG 6331 with PYTHONHASHSEED=2 (500), RNG 9331 with PYTHONHASHSEED=3 and
SYMPY_USE_CACHE=no (100). Each 7 maps, each 3 modes:
- 23,100 mode/map results compared against ordinary public subs, all either
  structurally equal (23,055) or exactly equal over QQ (45).
- All 23,100 also structurally identical to F32z-relaxed reference, including
  handoff (not a proof of arbitrary structural equivalence).
- 7,173 strict admitted results; 15,927 partial results. The strict results
  structurally identical to ordinary subs. No fallback in random grammar;
  targeted audits include fallback.
- 9,921 nested changes per mode, handoff mode 2,782 native delta handoffs
  plus 296 borrowed singleton results; 3,612 nonflat local boundaries
  rejected before speculative Mul construction. 77 changed flat normalization
  requests in handoff mode. These count multiple maps across expressions.
- Audit 270 mode/map comparisons to each of the two oracles; 3 exact
  equivalent structural differences from ordinary subs, all F32z-identical;
  72 unsupported-input comparisons within audit, 8 additional mode/hint/
  callback controls per mode. Input srepr unchanged.
- Initial pre-guard runs overlap and are not added to final counts.

## Timings

Five medians, milliseconds, prebuilt input, cleared caches before each mode
and rotating order. Every result checked against ordinary subs outside the
timer; differences from ordinary structure exactly checked in QQ. 12 maps
per row. Cold includes acquisition. Retained = first map untimed, clear
constructor/subs caches and counters, then time all 12 maps with retained
body/index; later index acquisition is charged.

| cold | xreplace | F32z | project | merge | handoff |
|---|---:|---:|---:|---:|---:|
| nested 1001 terms, sparse changing |35.843|47.454|52.725|13.562|12.112|
| same target |11.271|24.389|17.525|10.268|10.790|
| three shared child positions |48.599|47.698|43.039|11.376|12.000|
| dense 201 terms |23.279|22.910|25.115|18.951|17.937|
| collapse to constant |3.427|6.736|7.138|6.510|6.937|
| reported #22240, partial maps |38.053|32.725|39.169|32.453|33.705|
| partial factored |9.161|9.880|10.965|10.462|10.653|

| retained | F32z | project | merge | handoff |
|---|---:|---:|---:|---:|
| nested sparse changing |30.571|26.163|2.030|1.836|
| same target |9.238|6.097|1.828|1.605|
| three shared child positions |35.892|26.687|2.609|2.306|
| dense |15.471|16.450|14.264|11.851|
| collapse |4.354|4.631|4.407|4.244|
| reported partial |37.158|42.902|40.014|37.138|
| partial factored |9.170|9.188|10.021|9.671|

Five reps partial/factored: four of twelve maps structurally different
from ordinary subs for all modes, exactly equal; no structural mismatch
against F32z in randomized and audit cases. All other benchmark outputs
structurally equal to ordinary. Pre-guard run timings vary noticeably,
but same qualitative result; no claim that small differences meaningful.

Separate three-repetition cold run, actual ordinary subs included (ms):

| workload | ordinary | xreplace | F32z | merge | handoff |
|---|---:|---:|---:|---:|---:|
| nested sparse changing |63.441|28.654|35.244|8.012|8.570|
| three shared child positions |68.151|39.799|38.376|9.687|10.984|
| reported partial |890.774|37.384|33.974|42.219|40.002|

Variation between timing runs is substantial. On the reported partial maps,
the earlier F32z approach remains at least as attractive as nested merge;
large gain versus ordinary subs predates F33c.

Counts, one cold run per mode:
- 1001-term child sparse changing, 12 maps: project and merge each
  visit 24 projected terms (12 root, 12 child). Ordinary project still
  submits 12,012 retained terms to Add. Merge borrows 11,976 child terms
  in slices, submits only 12 retained root terms to ordinary Add, makes
  12 retained collisions (6 cancellations) and 12 local child merges.
  Nonflat changed root fallback 12 times, does not undo child work.
- Three shared positions, same child: 48 projected term visits, one
  nested Node, 24 borrowed child results across 12 maps. 12 child
  publications, not 36.
- Dense 201-term child: 1212 projected term visits, 937 retained
  collisions, 240 cancellations; merge smaller gain.
- Collapse: 1200 retained cancellations, 12 native scalar handoffs;
  avoiding these publications did not yield reliable cold speedup.
- Reported partial: 25 nested Nodes, 26 index builds, 293 nested changes,
  1804 projected visits, 14 native and 11 borrowed-singleton handoffs.
  Preparing many tiny indexes and local publication is not free.

## Conclusion and next experiment

Largest win is preserving the mathematical work of a wide nested Add at
the child boundary. Index-based processing without delta publication is
insufficient. The native handoff is correct in observed tests but its
benefit is workload-dependent; do not mandate it as a general protocol.
Broadly affected, many tiny sums, and nonflat parent cases leave more work.
Sparse nested retained run is about 16.6x faster than F32z, end-to-end roughly
4x; not a general substitution speedup.

Next: compare cost of querying tiny nested sums directly versus acquiring
their postings ("consumer pays"), then address the remaining parent
observation: communicate changed multi-term child contents/hash/identity
without demanding a decomposed Expr unless required. Preserve local
fallback and test strict and relaxed contracts separately.

## Reproduction

Unzip checkpoint into one directory. Put correct combined baseline on
PYTHONPATH, with synthetic _version.py if needed (see F33b_checkpoint.md).
From that directory:
    PYTHONPATH=/path/to/r_base python3.13 f33c.py audit
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=1 python3.13 f33c.py verify --n 500
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=2 python3.13 f33c.py verify --n 500 --seed 6331
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33c.py verify --n 100 --seed 9331
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=1 python3.13 f33c.py bench --reps 5 --modes xreplace z-poly project merge handoff
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=1 python3.13 f33c.py bench --reps 5 --warm --modes z-poly project merge handoff

The zip preserves dependencies (including the distinct F32z-era f32a.py),
final sources and raw logs. F32z and F33b checkpoints also available in
Library. Remote upload held for explicit approval of exact payload and
destination; local research proceeded. No remote file/ref change reported.
