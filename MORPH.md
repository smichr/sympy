# MORPH: topographic survey

Exploratory notes; no implementation or new public API proposed.

## Objective

Make ordinary substitution competitive with xreplace while retaining the mathematical
semantics of subs. Give receiving objects access to the substitution problem, rather
than only the next pair. Measure against current subs and xreplace; avoid imposing
planning costs on simple cases.

## Current dispatch

Basic.subs normalizes input, sorts unordered rules, removes identity substitutions,
and applies ordered pairs (or masks replacements with Dummies for simultaneous mode).
Basic._subs checks _aresame, calls _eval_subs, and otherwise traverses args and rebuilds
only on change. None means delegate; self means stop; another result means handled.
Lambda also overrides _subs itself, so an inventory of _eval_subs alone is insufficient.

## Survey of receiving classes

Initial source search and inspection of morph files; not an exhaustive repository audit.

| Location | Class | Responsibility |
|---|---|---|
| core/basic.py | Basic | dispatch, identity, traversal, reconstruction |
| core/symbol.py | Symbol | reinterpret as held Pow(x, 1) for power extraction |
| core/numbers.py | Number | signed numeric recognition |
| core/numbers.py | Infinity, NegativeInfinity | distinct atomic identity |
| core/add.py | Add | additive extraction, signs, constants |
| core/mul.py | Mul | factor extraction, multiplicity, noncommutative order |
| core/power.py | Pow | exponent extraction, branch validity, interval exponents |
| core/function.py | Application | function-head replacement, arity, nested arguments |
| core/function.py | Derivative | extract derivatives, valid differentiation variables, deferred Subs |
| core/function.py | Lambda | _subs override: binding, capture avoidance, original_new hint |
| core/function.py | Subs | ordered deferred substitution; doit consistency |
| functions/elementary/exponential.py | exp | share power recognition, function head / base conversion |
| functions/elementary/trigonometric.py | cot | singularity handling |
| functions/elementary/piecewise.py | Piecewise | condition-first traversal, discard unreachable branches |
| logic/boolalg.py | And, Or | short circuit, deferred TypeError, set extraction |
| logic/boolalg.py | Xor | set extraction |
| concrete/expr_with_limits.py | ExprWithLimits | scope across limits, antiderivative point evaluation |
| sets/conditionset.py | ConditionSet | separate base and condition scope |
| polys/polytools.py | Poly | native evaluation, generator rename, Expr fallback |
| polys/polytools.py | PurePoly | protect formal generators, coefficient substitution |
| polys/rootoftools.py | ComplexRootOf | prohibit internal substitution |
| series/order.py | Order | variable and expansion-point transformation |
| series/fourier.py | FourierSeries | protect expansion variable |
| series/formal.py | FormalPowerSeries | protect expansion variable |
| geometry/curve.py | Curve | parameter substitution can yield Point |
| geometry/entity.py | GeometryEntity | normalize sequence replacements to points |
| physics/units/quantities.py | Quantity | protect quantity identity |
| physics/control/lti.py | TransferFunctionBase | protect system variable, reconstruct transfer function |
| algebras/quaternion.py | Quaternion | substitute components and norm metadata |
| tensor/tensor.py | TensMul | avoid dummy index collisions |

## Observations

- Atomic recognition is not atomic traversal. Even Symbol participates in extraction.
- A receiver may reinterpret itself or a target in a different representation.
- Recognition, scope, evaluation order, and representation are orthogonal concerns.
- Piecewise and Boolean short circuiting can visit less than xreplace.
- Local batching must preserve parent evaluation and rule order. A child's final result
  alone is not always enough: intermediate child changes can collapse or alter a parent,
  or create a new target. A parent may also suppress child evaluation.
- Distinguish original, residual, and introduced material; don't reapply the same rule
  to newly introduced material unless the current contract calls for it.
- Dependency graphs on rules are useful but cannot certify independence of application.
- Do not require global pairwise dependency checks or full expression preflight.
- Scope-sensitive and downstream overrides need compatibility, not blanket batching.

## Existing tests as terrain markers

See core/tests/test_subs.py:
test_subs_dict, test_dict_ambigous (order and generated targets);
test_issue_6079 (identity versus equality);
test_add, test_no_arith_subs_on_floats (additive extraction);
test_mul, test_issue_5651 (factor and denominator extraction);
test_issue_6976, test_issue_10829 (power extraction);
test_subs_noncommutative (ordered factors);
test_functions_subs, test_recurse_Application_args (head replacement);
test_derivative_subs2, test_issue_17823 (derivative hierarchy);
test_simultaneous_subs, test_guard_against_indeterminate_evaluation (evaluation);
test_subs_Matrix, test_subs_AccumBounds (type and arithmetic changes);
test_Subs_subs, test_issue_12657 (deferred rules and infinity).
See core/tests/test_function.py: test_lambda_subs_capture, test_subs_in_derivative.

## Next survey questions

1. What minimal information must flow between parent and child to preserve observable
   intermediate evaluation without forcing full reconstruction?
2. Can exact-node lookup and extractive recognition share a representation?
3. Which receivers are transparent for a batch, which are barriers, and which can
   consume rules in native representations?
4. Inventory direct subs/_subs overrides and cross-module tests beyond the core.
5. Classify tests by receiving-object responsibility and rule/application independence.
6. Recover original performance reproducers and PUFH findings for a benchmark corpus.

No tests or benchmarks were run for this survey. Source coverage is provisional.
