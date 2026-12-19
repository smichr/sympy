# MORPH F33b — Merge using retained symbol postings

2026-12-19. Private research prototype, AI-assisted GPT-6.2.
No production SymPy classes, public API, or remote repository changed.

## Continuity

Recovered the F32z checkpoint archive (MORPH_F32z.zip) and the combined
asubs+psubs source archive sympy-morph-base(1).zip, ZIP comment
87e42ac83da64042ce86f08d241628fa738552d4. Prior conversation reports that F33
Add.merge passed 41,850 structural comparisons and reached 17.7 ms on #22240
(ordinary 5.07 s). That F33 source was not found among saved files or at
the experimental remote path. F33b reconstructs its proposed sparse-root
publication mechanism on the actual F32z sources; it does not claim to be
a line-for-line continuation of the missing F33 kernel.

The F33 unordered-substitution policy discussion is separate. Nothing here
changes unordered or explicit simultaneous substitution semantics.

## Question

Must Add.merge acquire a second index of coefficient-free terms when the
body already has symbol-to-root-term postings?

Four otherwise identical merge modes:

- keys: lazily build a dictionary of canonical residual factor tuples to
  original root positions on first collision lookup.
- postings: use the shortest existing posting list for any residual base;
  verify candidate key equality (never assume an index match is equality).
- memo: postings plus view-local memo of exact lookup results, including
  misses.
- auto: memo, but after cumulative candidate visits reach the number of
  original terms, build the full key index on the next lookup. This is a
  trial cost budget, not production tuning. Since each lookup examines
  at most n original positions, total candidate probes before promotion
  are bounded by 2n; this is *not* a bound on total elapsed time.

A matching original term necessarily occurs in all postings for variables
in its residual key. Select the shortest; exclude affected positions from
retained collisions. Match coefficient-free factor tuples; then combine
coefficients (including zero cancellation). Constant position managed
separately. Dense output sorts collected terms; sparse output sorts only
changed terms, binary searches their positions in the original canonical
args, and borrows unchanged slices. No sorting of unchanged terms on the sparse
path, no ordinary Add.flatten, no new persistent hashed expressions. Final
immutable args tuple allocation remains O(n) in the result size.

Strict F32z grammar only: exact rationals, ordinary assumption-free symbols,
positive integer powers, and wholly covered nested coefficient sums. No
partial nested sums, functions, inverses, custom classes, Float/infinity,
held forms, nondefault construction settings, dependent replacements or
scope/capture generalization; ordinary subs fallback. No new public methods.
Unusual callbacks etc are not proven safe in general.

## Verification

CPython 3.13.5, exact source archive with synthetic _version.py for import
(1.15.0.dev0+g87e42ac). Actual public subs is the structural oracle; also
compare F32z-strict and reversed explicitly ordered substitutions for
admitted cases. No expensive equivalence normalization in timed execution.

Final four-mode runs:
- PYTHONHASHSEED=1, RNG 3321, 700 expressions * 7 maps * 4 modes: 19,600,
  12,544 admitted; 8,662 retained collisions, 793 retained cancellations
  in each mode.
- PYTHONHASHSEED=2, RNG 6321, same counts 19,600 / 12,416 admitted;
  9,007 collisions, 762 cancellations per mode.
- PYTHONHASHSEED=3, SYMPY_USE_CACHE=no, RNG 9381, 150 expressions * 7 * 4:
  4,200 / 2,592 admitted; 1,926 collisions, 150 cancellations per mode.
- Total 43,400 structural comparisons (27,552 admitted, 15,848 fallback).
  All agree. 19,595 retained collisions and 1,705 cancellations *per mode*
  counting comparisons repeated by different maps. Not unique expressions.
- Final audit: 480 structural comparisons, 300 admitted; 8 fallback checks
  per mode after an admitted call; targeted auto escalation checked with
  three maps and 90 candidate visits before acquiring 81 key entries.
- Initial three-mode run separately passed 32,550 comparisons, but overlaps
  the final runs and is not added to the total. Pytest unavailable in this
  Python environment; no full suite claim.

## Timings

Median five repetitions (prebuilt input, clear constructor/subs cache before
each mode; mode order rotated). All results structurally compared to actual
public subs outside the timer. Cold includes body acquisition, indexes and
all maps. Retained runs call the first map before timing, clear caches and
counters, then time the complete sequence; later demand may still build
an index. Results in ms. Each synthetic case has 12 maps.

| workload | xreplace | F32z | keys | postings | memo | auto |
|---|---:|---:|---:|---:|---:|---:|
| sparse distinct (1001 args) |30.563|36.917|6.638|6.427|6.282|7.583|
| sparse same target (1001 args) |9.418|10.937|5.425|6.252|6.110|6.477|
| broad early collision (1001 args) |43.511|44.962|9.826|10.927|9.495|8.333|
| broad late collision (1001 args) |41.525|46.345|9.328|14.134|13.649|11.264|
| broad dense collision (301 args) |45.085|36.493|25.935|121.354|35.560|26.752|
| narrow dense (301 args) |23.033|23.253|16.639|17.932|17.620|18.013|
| flat changing (1000 args) |90.445|71.588|16.760|15.169|14.041|14.476|
| #22240 (84 reported one-hot maps) |46.101|22.498|17.853|18.431|18.112|18.614|

Separate initial cold benchmark #22240 (three reps, before adding auto):
ordinary 5375.309, xreplace 41.494, F32z 21.235, keys 16.237,
postings 16.596, memo 20.911. Timing variation between runs visible.

| after first call | F32z | keys | postings | memo | auto |
|---|---:|---:|---:|---:|---:|
| sparse distinct |26.959|1.508|0.579|0.667|0.587|
| sparse same target |5.590|0.427|0.442|0.476|0.442|
| broad early |32.716|1.666|1.033|1.040|0.984|
| broad late |30.885|2.107|5.671|5.172|2.636|
| broad dense |37.826|31.207|124.029|31.439|27.965|
| narrow dense |22.276|13.557|15.908|15.308|15.254|
| flat changing |61.049|7.201|5.666|6.138|5.115|

Key counts (single cold run):
- sparse distinct: keys builds 1001 entries; posting modes inspect 12
  candidates for 12 matches, never build second index. 6 cancellations,
  54 binary comparisons. Same target: memo inspects 1 candidate, 11 hits.
- broad late: postings 5934 visits; auto 1497 then 1001 key entries.
- broad dense: postings 110705 visits; memo 11325; auto 316 then 301
  key entries. 1456 matches, 389 cancellations.
- narrow dense: postings 1456 visits, memo and auto 150 visits +1306 memo
  hits; auto avoids building a second index.
- flat changing: 84 lookups, 168 visits, no collisions, 840 binary compares;
  auto avoids 1000 additional key entries.

Single exploratory tracemalloc run, retained after 12 calls + cache clearing
and GC (KiB, not process memory):
sparse distinct keys 286.8 / postings 128.66 / auto 128.96;
broad late keys 249.38 / postings 118.54 / auto 226.02;
broad dense keys 69.50 / postings 53.94 / auto 74.41.
Includes Python allocations retained by session and source objects since
tracing started, not solely indexes; order/cached assumptions can affect
measurements. Index entry and candidate counts are stronger evidence.

## Conclusion / next

Do not insist on constructing a permanent coefficient index merely because
merge is a mathematical operation that can use one. Existing postings
suffice for small interaction neighborhoods; when those neighborhoods
overlap heavily, indexing the complete key earns its cost. Auto was not
universally fastest, e.g. key-only mode wins for same-target or dense rows
in some runs. The measured threshold is not claimed optimal.

Next investigate applying this same delta boundary to *nested partial*
coefficient sums (F32z-relaxed), including type-changing child results and
local fallback. Separate the mathematical changes from final argument
publication. Verify exact structural agreement wherever strict semantics
are promised and explicitly record exact-equivalent structural differences
only on the research-only relaxed path. Do not globally disable evaluation.

## Reproduction

Unzip this archive, point PYTHONPATH to the actual combined source snapshot;
the source archive lacks version metadata, so add a local synthetic
sympy/_version.py with __version__ = "1.15.0.dev0+g87e42ac" and
__commit_id__ = "g87e42ac83da64042ce86f08d241628fa738552d4" if needed.
Invoke from the extracted checkpoint directory:
    PYTHONPATH=/path/to/r_base python3.13 f33b.py audit
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=1 python3.13 f33b.py verify --n 700
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=2 python3.13 f33b.py verify --n 700 --seed 6321
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33b.py verify --n 150 --seed 9381
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=1 python3.13 f33b.py bench --reps 5 --select collide/500/12 collide-same/500/12 fanout/500/12 fanout-late/500/12 fanout-dense/150/12 dense/150/12 flat-changing/1000/12 --modes xreplace z keys postings memo auto
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=1 python3.13 f33b.py bench --reps 5 --warm --select collide/500/12 collide-same/500/12 fanout/500/12 fanout-late/500/12 fanout-dense/150/12 dense/150/12 flat-changing/1000/12 --modes z keys postings memo auto
    PYTHONPATH=/path/to/r_base PYTHONHASHSEED=1 python3.13 f33b.py bench --reps 5 --select reported/84/all --modes xreplace z keys postings memo auto

Archive includes only experiment and dependency sources, checkpoint and raw
logs (not entire SymPy). No full-suite proof, no public behavior change.
