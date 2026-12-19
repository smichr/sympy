# MORPH F32z — Zero-copy views

2026-12-19 · Private experimental checkpoint · AI-assisted (GPT-6.2)
SymPy snapshot 87e42ac83da64042ce86f08d241628fa738552d4
(1.15.0.dev0+g87e42ac), Python 3.13.5.
No changes to SymPy production code, public API, or remote repository. No full
SymPy test suite run. The code exercises only the conservative exact rational
polynomial grammar certified by F32x/Y; this is not yet an implementation of
general boundary-aware subs.

## Motivation and decision

F32y established a target-independent mathematical body and optional root-term
postings. It compiled target-specific projected terms, and rejected nested
Add coefficients if their symbols were not fully specified. Chris noted that
some equivalent-but-different results were consequences of automatic Number*Add
(two-argument Mul) distribution; it is preferable to let the consumer request
factor_terms than sacrifice a substantial speedup to reproduce incidental form.

F32z separates strict historical structure, structurally different but exactly
equal polynomial results, and mathematical failure. The latter is never
acceptable. For the experimental, explicitly relaxed partial-polynomial path,
the second is recorded, not normalized away.

Representative example:
    e = (a+1)*(b+c*(a+1)); d = {b:0,c:-1}
    ordinary: -(a+1)**2
    F32z:     (-a-1)*(a+1)
    factor_terms(F32z): -(a+1)**2
Within distribute(False), ordinary and xreplace also agree structurally for
this example. That is evidence for the diagnosis, not a proof that every
possible structural difference is due to Number*Add.

## Architecture

- Retain F32y's target-independent immutable body. A view contains only
  frozensets of keys and affected root positions, and a completeness flag.
  No copied per-term key/residual tuples; "zero-copy" describes the view, not
  acquisition of the underlying body or temporary evaluation structures.
- Complete coefficient coverage: direct native rational evaluation, borrowed
  residual factor args, accumulation of changed contributions, final Add.
  Maintain prior strict admission and structural contract.
- Partial coefficient coverage: recursively evaluate nested coefficient sums,
  borrow unchanged original nodes, memoize shared child results, merge changed
  contributions, short-circuit exact zero, publish residual sums/products.
- Optional native handoff: when all terms of a child Add changed and the result
  collapses to at most one contribution, return its native coefficient/factors
  rather than first building an Expr to pass to its parent. Experimental flag,
  not required by the main path; benchmark gain mixed.
- Admission still uses ordinary symbols, exact finite rational replacements,
  canonical expressions in the accepted finite rational polynomial grammar,
  and supported constructor configuration. Unsupported cases fall back to
  existing subs. Scope, assumptions, poles, nonpolynomials, dependent patterns,
  custom/held forms, infinite and inexact values are not generalized here.
- No factor_terms, expand, heuristic equivalence or exact polynomial comparison
  in the timed execution. Exact QQ polynomial equality is a verification-only
  oracle for structural differences. Verification also compares reversed
  ordered substitution lists when admitted.

## Timing (median elapsed milliseconds, includes acquiring body and view)

Each row uses the named workload and all its maps. Cache cleared before each
timed mode; modes rotated, correctness checked after timing. Main exact
issue expression from #22240 is included in F32x_issue22240_expr.txt; partial
maps are seeded rational examples, not reported user inputs. Separate timing
runs may vary and should not be interpreted as precise tiny differences.

| workload | ordinary | xreplace | Y-lazy | Z-strict | Z-poly |
|---|---:|---:|---:|---:|---:|
| reported/84/all | 5437.73 | 45.77 | 20.69 | 21.59 | 21.29 |
| reported/mixed-keys (12) | 1373.30 | 38.55 | 22.76 | 18.60 | 18.93 |
| reported/partial/1 (42 keys) | 68.45 | 6.01 | 69.34 | 78.88 | 5.77 |
| reported/partial/12 (changing 42 keys) | 776.98 | 36.33 | 849.33 | 821.13 | 31.38 |
| flat-changing/1000/12 | 714.08 | 80.53 | 71.32 | 84.86 | 70.85 |
| flat-same/1000/12 | 714.39 | 74.21 | 93.55 | 62.54 | 71.07 |
| flat-miss/1000/12 | 207.25 | 11.86 | 9.24 | 7.95 | 8.10 |
| onehot/24/all | 135.94 | 6.17 | 3.16 | 3.27 | 3.12 |
| rational/84 | 144.58 | 6.78 | 5.28 | 4.98 | 5.36 |
| partial-coeff/24 | 7.59 | 2.29 | 8.67 | 8.29 | 1.46 |
| partial/factored (12) | 21.97 | 8.61 | 21.61 | 22.09 | 10.16 |

All rows matched ordinary structure except the deliberately factored row, with
4 of 12 different structures for both xreplace and Z-poly, exactly equal in QQ.
Z-strict falls back where partial coverage is rejected. Big workload medians
3 repetitions, smaller workloads 5.

## Memory (tracemalloc KiB; incremental retained and peak allocations)

| workload | Y body | Y body+plan | Y peak | Z body | Z body+view | Z peak |
|---|---:|---:|---:|---:|---:|---:|
| reported/84/all | 69.15 | 134.42 | 142.67 | 69.03 | 81.89 | 90.10 |
| flat-changing/1000/12 | 307.07 | 310.34 | 347.57 | 306.95 | 308.56 | 347.46 |
| reported/partial/1 | 69.03 | 69.06 | 75.63 | 69.15 | 76.07 | 78.28 |

Y rejects the partial row; Z accepts it. Dense view retention falls by 39%;
the body itself is not eliminated. Sparse view savings are small.

## Verification

Five deterministic randomized runs (two 700-expr runs, one 150-expr with cache
disabled, one 400-expr test of the optional handoff, and one 100-expr handoff
run with cache disabled). Seven maps per expression, including repeated and
changing key sets. Counts count a mode/map comparison, not distinct expressions.

- 46,550 randomized mode/map comparisons, 46,488 structurally identical and
  62 exactly equal with differing structure; zero observed mathematical errors.
- Strict mode: 14,350 structural comparisons, including 5,435 admitted and
  8,915 fallback; all prior F32x admitted cases retain structure.
- Relaxed indexed and scan modes each: 14,350 comparisons, 31 exact-equivalent
  structural differences; complete coverage always matched structure.
- Optional native handoff: 3,500 comparisons (including 700 with cache off),
  all structurally equal on these seeds. Not proof of structural equivalence.
- Focused audit: 42 structural comparisons, 2 equivalent different structure,
  8 additional control checks. No mathematical failures.
- Additional smoke run excluded from aggregate; alternate-order assertions
  and bench assertions also not counted in the total.

## Handoff ablation

Separate medians (5 reps): Z-poly -> Z-handoff:
partial-coeff/24 1.48 -> 1.36 ms; reported/partial/1 5.94 -> 5.28 ms;
partial/factored 8.33 -> 8.79 ms. Promising direct contribution mechanism but
not uniformly faster. Retain as optional research ablation, not default.

## Next investigation

Before expanding the eligible grammar, distinguish unavoidable final publication
from repeated reconstruction on a broader realistic corpus, and consider the
Add.merge idea: native contributions arriving at the receiver should be merged
with existing retained terms without forcing a full recomputation of its
mathematical body. Preserve ordinary fallback. Revisit semantic differences
explicitly before changing public subs. Independent assessment would be useful
at the boundary between this prototype and real integration.

## Reproduction

Place files beside r_base (the specified SymPy source snapshot).
    PYTHONPATH=r_base python3.13 f32z.py audit
    PYTHONPATH=r_base PYTHONHASHSEED=1 python3.13 f32z.py verify --n 700
    PYTHONPATH=r_base PYTHONHASHSEED=2 python3.13 f32z.py verify --seed 6219 --n 700
    PYTHONPATH=r_base SYMPY_USE_CACHE=no PYTHONHASHSEED=3 python3.13 f32z.py verify --seed 9321 --n 150
    PYTHONPATH=r_base PYTHONHASHSEED=4 python3.13 f32z.py verify --n 400 --seed 12321 --handoff
    PYTHONPATH=r_base SYMPY_USE_CACHE=no PYTHONHASHSEED=5 python3.13 f32z.py verify --n 100 --seed 8361 --handoff
    PYTHONPATH=r_base python3.13 f32z.py memory --reps 3
    PYTHONPATH=r_base PYTHONHASHSEED=1 python3.13 f32z.py bench --reps 5
    PYTHONPATH=r_base PYTHONHASHSEED=1 python3.13 f32z.py bench --reps 5 --modes ordinary xreplace z-poly z-handoff --select partial-coeff/24 reported/partial/1 partial/factored
Raw logs contain counters and representative differences.
