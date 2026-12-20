# F35 — Final evaluation and disposition of MORPH

2026-12-20. AI-assisted GPT-6.2. This is the closing evaluation, not
an additional optimization sequence. F34 is unchanged:
smichr/sympy:morph 24d8bbb6241c9e332ec3fbb667266ef203c168a2.
Journal F34 50573229dbded327c1d39e0021b7b216da75dd58.
Reconciled SymPy 1.15.0.dev0+g842f2ae, source subtree
d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, Python 3.13.5,
Linux x86-64. No production changes. Windows timing still unmeasured.

## Correctness: existing tests actually dispatched through F34

evaluate.py installs a test-only Basic.subs wrapper in a single pytest
process, restoring the original in finally. Original instructions,
kwargs, ordered pairs and all non-admitted signatures are delegated.
First run evaluates plain exact numeric dictionary inputs only,
matching F34's interface. A second, explicitly separate evaluation
also converts a single plain Symbol -> exact integer/rational pair to
a one-entry dict for Session; this is a test-only adapter, not an
implemented production API. It preserves original arguments for the
oracle. Each strict/anchored/miss native result is checked with
_aresame against original subs and returned to the unmodified test.
Legacy cases retain original behavior. A reentrancy guard ensures
fallback and oracle calls use the original public method. This
verification adds substantial work and is not a timing benchmark.

pytest 9.2.0, Hypothesis 6.130.5 (system package), autoload disabled;
SymPy's conftest and pytest helpers active. Omit marked slow/tooslow
tests; core entire directory, cross ten selected modules in calculus,
Piecewise, polytools, inequalities, numeric/polysys, ODE subscheck,
rational/line integrals and matrix solvers. No full SymPy suite.
First core log predates the pair-adapter switch in evaluate.py; the
dict-only behavior is the same, with additional PATH_KIND instrumentation
in the final script. Initial environment setup failure from missing
pytest/Hypothesis native wheel resolved using available test packages;
final test runs below are successful.

| Run | Passed | Skipped | Deselected | Xfailed | Native structural checks |
|---|---:|---:|---:|---:|---:|
| Core, dict only | 2054 | 73 | 2 | 23 | 0 |
| Core, pair adapter | 2054 | 73 | 2 | 23 | 83 |
| Cross modules, pair adapter | 354 | 0 | 9 | 5 | 220 |

All pytest exit code 0. Full core repeated; 2,408 distinct passed
test instances across core and cross (not 4,462), 73 skips, 11
deselected, 28 xfails. Pair adapter total 303 checked native results/
misses: 187 strict transformations and 116 misses; no anchored
invocation observed. Zero structural mismatches. These complement
F34's 16,779 checks (including historical fallback counts and
deliberately generated anchored cases); do not add them as independent
new mathematical proofs. In the dict-only core run every one of
147 numeric-dict calls delegated. Test pass count by itself would
have overstated the degree of actual native exercise.

## Reach: source call sites and observed invocations

census.py AST counts .subs calls in non-test/non-testing/non-benchmark
source. Counts syntax, not inferred runtime types or guaranteed
Basic receivers. 1,464 sites: 1,038 two-positional (70.9%), 285 one
other argument with unknown runtime type, 106 literal dict, 17 keyword
options, 16 literal sequence/iterable, 2 dict comprehensions. Solvers
443, physics 182, integrals 164, functions 129, core 91, series 79,
simplify 61, concrete 47, polys 35. These are unweighted call sites.

Dynamic counts from two pair-adapter test runs (source callers,
not test files): 9,710 core + 14,702 cross = 24,412 recorded calls.
Core source: 13 numeric dict (all legacy); 291 numeric pair (65
strict, 14 miss, 212 legacy). Cross source: 23 numeric dict
(12 strict, 11 legacy); 440 numeric pair (100 strict, 94 miss,
246 legacy). Combined 177 strict changed results (0.73% of
observed source calls), 108 misses (0.44%), no anchored results.
Even the speculative single-pair adapter is very narrow. Without
it, the cross run's 12 numeric-dict strict cases are the only
source-level native transformations observed among the dictionary
inputs in these two groups. Actual frequency is workload-dependent.
Guarded fallback/oracle calls suppress nested wrapper observations;
the counts are only test traces, not production telemetry or an
unbiased user workload census. Do not claim 0.73% is universal.
No external user code was inspected.

## Actual source-call timings

After restoring Basic.subs, 24 bounded first-seen source examples
from the cross tests (eight strict, eight miss, eight legacy), one
site/path each. Median of seven samples, global clear_cache outside
the clocks, compare original arguments against fresh Session or
retained Session. All comparisons already checked in tests. These
are illustrative invocations, not randomly sampled estimates.
Microseconds, from F35_cross.log:

| Actual caller | Path | Type | Ordinary | F34 cold | F34 retained |
|---|---|---|---:|---:|---:|
| calculus/util.py:276 | strict | Pow | 93.749 | 32.979 | 10.095 |
| core/expr.py:1014 | strict | Add | 42.504 | 30.395 | 14.021 |
| calculus/util.py:292 | strict | Mul | 44.667 | 64.877 | 36.664 |
| functions/elementary/piecewise.py:486 | strict | Mul | 18.618 | 69.844 | 15.453 |
| core/function.py:680 | strict | Symbol | 3.105 | 20.781 | 9.124 |
| functions/elementary/piecewise.py:1497 | strict | Symbol | 3.455 | 23.185 | 14.181 |
| functions/elementary/trigonometric.py:1582 | strict | Symbol | 4.537 | 18.607 | 9.955 |
| functions/elementary/trigonometric.py:3084 | strict | Symbol | 3.856 | 17.796 | 9.684 |

Two of eight selected strict cases faster cold, four of eight faster
retained, four bare-symbol cases slower even retained. Misses generally
too small to amortize acquisition; unsupported inputs add decision/
acquisition overhead. This is consistent with consumer pays: do not
acquire mathematical bodies for a trivial one-shot substitution.

## Portable one-shot and retained overhead controls

overhead.py runs independent examples, 11 rotated median samples
(microseconds per call). Clear caches before clock for ordinary/cold/
retained; the separately labeled cached controls prime the same
mapping before clock. Retained Session never remembers a past
replacement's value/result; repeated ordinary cached calls can be
very cheap. All outcomes checked structurally. Exact mapping vs
single-pair original arguments are indicated in the workload names.

| Workload | Ordinary | F34 cold | F34 retained | Ordinary cached | F34 retained cached |
|---|---:|---:|---:|---:|---:|
| symbol pair | 5.779 | 42.032 | 8.884 | 4.146 | 6.530 |
| tiny pair | 27.431 | 35.462 | 12.969 | 4.937 | 9.875 |
| tiny dict | 271.953 | 43.384 | 14.512 | 28.031 | 11.246 |
| float fallback dict | 29.625 | 34.512 | 38.226 | 15.103 | 18.447 |
| symbol change fallback dict | 86.619 | 98.107 | 108.471 | 20.661 | 24.216 |
| coupled fallback dict | 202.241 | 258.244 | 194.540 | 28.903 | 34.271 |
| compound fallback dict | 63.615 | 147.409 | 78.967 | 18.468 | 20.200 |
| flat sparse 20 | 282.000 | 131.266 | 26.860 | 7.852 | 21.912 |
| flat sparse 200 | 952.648 | 1201.939 | 50.094 | 11.226 | 31.327 |
| anchored 40 | 2187.416 | 1789.824 | 499.022 | 10.596 | 405.474 |
| reported single partial | 79648.053 | 3616.833 | 1299.798 | 54492.405 | 1035.631 |

Small microseconds can vary by machine/load. Route selection is not
timed here as an unconditional Basic.subs dispatch; cold includes
the Session call, but this is a potential consumer interface, not
a production fast-path threshold. Same-replacement ordinary cache
can win substantially, especially on anchored 40; for different
maps the retained decomposition has a different lifetime benefit.
Recall F34 separate actual 12-map reported partial ~51x cold and
48x retained; 84-map full one-sample ~318x cold/346x retained;
memory full F34 187/575 KiB retained/peak vs F33m 82/247 KiB.
F35 does not remeasure full 84-map memory/timing. No Windows
measurements, no production-implementation memory/overhead evidence.

## Final decision

**Do not install the current F34 engine as a general unconditional
Basic.subs rewrite.** The original goal of a general 10–100x speedup
is not established. The discovery that native exact numerical
coefficient/power maps, receiver-local projection, immutable source
sharing, exact merge, deferred construction and producer/consumer
handoff avoid substantial work is real. F34 is a readable,
standalone strict proof of concept for repeated exact rational
polynomial substitution and selected large one-shot cases.
Construction avoidance, not universal memoization, is the central
result. Its strict structural contract replaces F33's relaxed
equivalence check; conservative admission limits its applicability.
The ordinary Symbol->Symbol/change-of-variables, Float, compound
extractive, ordered/coupled and simultaneous paths remain legacy.
This is a decisive limitation, not a reason to keep conducting
microexperiments.

A future production proposal should start with a demonstrated real
consumer of many distinct coefficient maps over one acquired body,
or a proven narrow large-expression opportunity with a cheap
preflight. Let the existing API own the semantics. No public
Session API proposed here; do not allocate a Session on every
subs call. Treat this research branch as a reusable design and
benchmark archive, not as a merge-ready production branch. A
targeted PR needs its own code review, full suite, Windows benchmark,
and cost accounting; that is normal software integration rather
than another F-series research stage. No additional F36 planned.

## Reproduction

Use current matching SymPy source and F34 directory on PYTHONPATH,
with working pytest and Hypothesis dependencies (adapters only for
tests, no source modifications).

```sh
export PYTHONPATH=/path/to/rebased/sympy-checkout:/path/to/morph/experiments/F34
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
PYTHONHASHSEED=1 python evaluate.py core --no-samples
PYTHONHASHSEED=1 python evaluate.py core --pair-adapter --no-samples
PYTHONHASHSEED=2 python evaluate.py cross --pair-adapter
PYTHONHASHSEED=1 python census.py
PYTHONHASHSEED=2 python overhead.py
```

On Windows PowerShell, from the F35 directory (set paths to the
actual local repositories):

```powershell
$env:PYTHONPATH = "C:\path\to\sympy;C:\path\to\sympy\morph\experiments\F34"
$env:PYTHONHASHSEED = "2"
python overhead.py
python ..\F34\bench.py --reps 3
```

The benchmark scripts also work without previous experimental modules
when --archive is omitted. User's machine is needed for its real
timings. Research complete; report the measured limits rather than
another open-ended optimization attempt.
