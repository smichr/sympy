# F34 — Independent, structural-contract consolidation

2026-12-20. AI-assisted GPT-6.2. A standalone research prototype;
no edits to production SymPy or new public API. Baseline F33m
head2 from sympy:morph 6554f7b930f3100a8cb80f32b4ada8288e4ec181;
F33n closure 2ccbfe4ba93d176124f207e0a7a0ea6de7270bc1.
Reconciled SymPy 1.15.0.dev0+g842f2ae, sympy/ tree
d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, Python 3.13.5.

## Design

Remove the nested experimental subclasses and policy pipelines.
morph.py is 459 lines including documentation and whitespace, imports
only Python and SymPy. No F32/F33 implementation imports. A single
private Session binds one immutable source with a target-independent
Body, Terms and Factors (rational coefficient and positive symbol
power/factor tuples). Child Bodies share by identity. Receivers build
postings/key indices on demand and retain only the last local projection.
One current-map memo borrows child results; no history of values.
Contribution is a normalized rational/factor key pair. One collect
function coalesces exact keys and drops zero. One merge handles
retained-key collisions, constant and a singleton/zero handoff.
An owned map is consumed by merge; a nontrivial result is an immutable
mathematical delta (tuple contents, cached ordinary representation).
A collapsed child supplies its coefficient and factors; repeated
positive symbol bases are coalesced in a native power dictionary.
A surviving Add delta is materialized when a parent needs its factor.
Use ordinary exact Basic.compare ordering; sparse slice merge reuses
unchanged terms. No wide-prefix machinery, adaptive retention,
head2 projected sort keys, or duplicate ownership-policy code.
The ordinary constructors and private _from_args are used only for
validated normalized keys within this restricted grammar.

## Structural compatibility, not relaxed polynomial equality

Admission: ordinary canonical exact rational polynomials in plain
Symbols and their positive integer powers, products with Add children.
Reject held/noncanonical shapes and unsupported types, assumptions,
noncommutative symbols, fractional/negative exponents, Floats,
postprocessors or evaluate/distribute false. Mapping must be an exact
dict of plain Symbols to exact integer/rational values (or Python int).
All kwargs, ordered pair sequences, symbol-to-symbol/coupled cases,
simultaneous, compound/extractive and unsupported cases go to original
subs with original input and options. No assumption that xreplace is
a substitute for subs. No coercion of unusual mappings. Session is a
single-threaded research interface, not a general public method change.

Strict route: if every nested child symbol is assigned an exact
numeric value, all child contributions are scalar by completion.
The final result is an ordinary canonical flat polynomial in residual
outer symbols. This includes all flat polynomials and the reported
full-coverage one-hot case.

New structural certificate for partial nested coefficients:
take the union of target symbols and the entire child-symbol alphabet.
Every nonconstant outer term has an unassigned nonempty monomial in
symbols outside that union; these anchor monomials are pairwise
distinct. At most one Add child in each term and each such child is
flat. A stable anchor is unaffected by every rule and cannot arise
from the coefficient child, so different root terms cannot collide
at any intermediate step. An anchored parent cannot become a lone
Add subject to a different distribution history. If the flat child
collapses to a monomial/scalar at some earlier step, further exact
numeric substitution cannot turn that monomial back into a multi-term
sum. Therefore each anchored coefficient can be evaluated with the
same canonical outcome as sequential numeric subs; no reliance on
expanded-polynomial equality. Overlapping *coefficient* symbols in
parent and child are merged as positive powers on a child collapse;
anchor symbols remain disjoint. Canonical input validation, exact
numeric arithmetic and the constructor gate remain obligatory.

This is a sufficient, conservative certificate, not a claim that
unanchored partial cases are mathematically unsafe or impossible to
optimize. No relaxed route: if neither strict coverage nor this
certificate holds, delegate. Actual reported 83 outer terms have
distinct unassigned geometric anchors in the 12-map partial workload.
The full 84-map one-hot workload has its separate strict route.
Both workloads reproduce the reported arithmetic expression instead
of executing the original reporter's code; the partial maps are
synthetic (42 out of 84 coefficients, seed 3219). No code is imported
from old engines to implement F34; optional benchmark archive
reference uses the real F33m head2 solely for measurement.

## Verification

All comparisons are structural using _aresame, including legacy
delegations. Check source srepr unchanged and clear caches before
both oracle and candidate. No QQ-equivalent exception.

| Test | strict | anchored | miss | legacy | total |
|---|---:|---:|---:|---:|---:|
| Focused (each cache state) | 33 | 103 | 125 | 299 | 560 |
| Random 3414 | 827 | 306 | 79 | 4988 | 6200 |
| Random 6414 | 695 | 307 | 139 | 5059 | 6200 |
| Random 9414 cache disabled | 186 | 67 | 25 | 1272 | 1550 |
| Historical wide | 0 | 0 | 0 | 713 | 713 |
| Historical dense | 0 | 0 | 0 | 420 | 420 |
| New deliberate anchored | 1 | 479 | 0 | 0 | 480 |
| Reported full 84 | 84 | 0 | 0 | 0 | 84 |
| Reported partial 12 | 0 | 12 | 0 | 0 | 12 |

Grand total 16,779 structural comparisons (1,859 strict,
1,377 anchored, 493 miss, 13,050 legacy). Historical wide and dense
controls explicitly delegate; their original microbenchmark gains
are not preserved. Most historical random nested cases also delegate.
These fallback counts are not native-path verification. In addition
to the native random and focused tests, 479/480 deliberate anchor
cases execute the anchored path: independently varying flat
coefficient polynomials, exact values, surviving/collapsing children,
shared coefficient bases and distinct immutable anchors.
Focused tests assert path where appropriate, including coupled and
simultaneous mappings, noncommutativity, held cases, postprocessors,
evaluate/distribute, rational/zero/type collapse, collision and
sparse changes. No full SymPy suite or external caller census.

## Benchmarks

Host/source as above, ordinary/source constructed outside timer.
Cold includes Session acquisition; retained warm one map outside timer
and clear global caches before timed sequence. 3-repetition elapsed
medians, rotated implementation order, except 84-map full control
has one sample per cold/retained policy due to ordinary runtime.
Time unit ms per complete sequence. F33m actual head2, not a rewrite.
All F34 outputs structural; F33m on the known partial/factored fallback
has four structural discrepancies per sequence (12 over three rounds).
Do not claim F33m failed mathematically in those cases.

| Workload | cold ordinary | cold F34 | cold F33m | retained ordinary | retained F34 | retained F33m |
|---|---:|---:|---:|---:|---:|---:|
| reported one partial map | 89.067 | 3.5131 | 3.8669 | 83.8955 | 1.2617 | 1.4124 |
| reported 12 partial maps | 1042.4157 | 20.5249 | 21.5235 | 1068.4892 | 22.3385 | 19.0530 |
| reported 84 full maps (one sample) | 7348.3748 | 23.0768 | 22.8170 | 6095.6692 | 17.5979 | 17.1892 |
| flat sparse 12 maps | 9.0958 | 1.2931 | 7.1732 | 8.0914 | 0.3201 | 4.7990 |
| anchored 12 maps | 39.8747 | 10.0021 | 15.8575 | 39.9804 | 8.3105 | 15.4098 |
| deliberately delegated 12 maps | 20.6804 | 21.0505 | 9.5406 | 21.1725 | 22.1101 | 8.8687 |

Reported 12 partial: roughly 51x cold and 48x retained vs ordinary;
F34 retained about 17% slower than F33m but cold slightly faster.
Original full one-hot sample ~318x cold/~346x retained; do not treat
one sample as precise general speedup. Single partial map ~25x cold;
flat sparse ~7x cold/25x warm; anchored stress ~4x cold/4.8x warm.
Fallback ~2%/~4% slower than ordinary in this sample. These are
synthetic/reported benchmarks, not a universal performance promise.

Incremental retained/peak KiB by tracemalloc, same workload, one
sample each, measured separately from timing with output list still
present until end of timed work (deleted before final memory reading).

| Workload | F34 retained / peak | F33m retained / peak |
|---|---:|---:|
| reported single | 164.08 / 217.86 | 131.48 / 210.77 |
| reported partial | 166.12 / 558.15 | 134.27 / 582.54 |
| reported full | 187.01 / 575.41 | 81.59 / 246.96 |
| flat sparse | 99.08 / 150.18 | 57.58 / 174.14 |
| anchored | 164.99 / 673.94 | 159.02 / 639.65 |
| fallback | 16.95 / 453.76 | 16.46 / 192.89 |

F34 simplifies by retaining source support sets per body/term and
indices. Memory on full-coverage is materially higher (both retained
and peak about 2.3x F33m, absolute <600 KiB peak for this fixture).
Partial retained memory +24%, peak lower. Do not hide the tradeoff
or extend F33 with another memory microexperiment. F33m takes a
different mathematical path on fallback; peak values not directly
comparable to strict outputs there.

## Disposition

F34 meets the initial integration-prototype gate: single independent
module, exact structural checks, actual performance on both reported
workloads and explicit conservative fallback. It is not a proposed
patch to Basic/Add/Mul or a general replacement for subs. Do not add
back all the old branches just to improve synthetic wide workloads.
The final F35 evaluation should decide if further integration is
warranted: broad existing tests and real caller inventory, general
single-map overhead, strict admitted path and fallback coverage,
user's Windows timings and memory, review of constructor/legacy
contracts including asubs/psubs. Consider memory tradeoff before a
production PR. Symbol-to-symbol and compound extraction remain legacy.
No universal claimed speedup, and no additional F33-style series.

## Reproduction

Run with reconciled SymPy package. The arithmetic expression fixture
is in issue22240_expr.txt; workloads.py and verify.py independent
of old engines. Only optional benchmark comparison imports F33m.

```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 verify.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 verify.py audit
PYTHONHASHSEED=1 python3.13 verify.py reported
PYTHONHASHSEED=1 python3.13 verify.py reported-full
PYTHONHASHSEED=1 python3.13 verify.py random --n 600 --seed 3414
PYTHONHASHSEED=2 python3.13 verify.py random --n 600 --seed 6414
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 verify.py random --n 150 --seed 9414
PYTHONHASHSEED=2 python3.13 verify.py wide --n 100 --seed 3414
PYTHONHASHSEED=2 python3.13 verify.py dense --n 60 --seed 3414
PYTHONHASHSEED=2 python3.13 verify.py anchored --n 80 --seed 3414
PYTHONHASHSEED=2 python3.13 bench.py --archive /path/to/previous/F33/scripts --reps 3
```
