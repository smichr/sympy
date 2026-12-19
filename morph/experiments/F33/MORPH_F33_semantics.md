# MORPH — F33 decision note: uncoupled unordered substitutions

2026-12-19. Discussion with Chris Smith after F32z.
Status: **proposed semantic change**, not implemented or accepted upstream.
Tested against SymPy snapshot 87e42ac83da64042ce86f08d241628fa738552d4.

## Motivation

Chris proposed deferring evaluation with evaluate(False) followed by a final
touch, especially for multiple uncoupled symbol substitutions, e.g.
{x: 1, y: 2} or {x: z, y: t}. If no replacement introduces another target,
there need not be a dependency between the rules themselves. However,
intermediate evaluation can discard information still needed by another rule.

## Reproduced examples

Actual tested results (nan is S.NaN; see executable regression below):

| Expression | Rules | Ordinary subs | simultaneous=True |
|---|---|---|---|
| (x - 1)/(y - 2) | {x: 1, y: 2} | 0 | nan |
| (x - z)/(y - t) | {x: z, y: t} | 0 | nan |
| x + y | {x: y, y: 2} | 4 | y + 2 |

For the first expression, the two explicit sequential orders give 0 and
nan respectively. Applying the first rule alone simplifies the numerator to
zero and the expression to zero, discarding the denominator before the next
rule can establish that it vanishes.

Chris's observation: for unordered uncoupled substitutions, the set of
conditions ought to be applied together; returning 0 prematurely assumes the
denominator is defined and nonzero. Returning nan for these examples preserves
the indeterminate form revealed by applying all conditions. This does not
restore domain restrictions already lost during construction of the original
expression.

## Proposed policy for discussion

- Preserve ordered-list semantics. Explicitly sequential requests remain
  ordered; explicit simultaneous requests retain their existing contract.
- Consider simultaneous mathematical interpretation by default for unordered,
  uncoupled symbol rules (initial conservative admission: unique ordinary
  Symbol keys, exact finite rational or ordinary Symbol values, no left-side
  key in another right-side expression after discarding no-op rules).
- Dependent mappings, compound patterns, and binding/capture semantics require
  separate decisions; do not assume that every unordered map can safely switch.
- Do not conflate successful mathematical equivalence in the exact polynomial
  grammar with a license to change evaluation order throughout SymPy.
- Do not implement this by globally changing evaluate. It clears the global
  constructor cache and may affect internal recognizers; deferred raw nodes
  can also grow or retain eliminated terms. Touching everything can evaluate
  unchanged, deliberately held subexpressions.
- A one-pass, boundary-aware receiver with native mathematical contributions
  is the promising mechanism. Keep legacy fallback for cases not certified.
- If changing the public default is unaccepted, use the grouped fast path only
  where it preserves current semantics or where simultaneous behavior was
  explicitly requested.

## Performance evidence (exploratory)

Median of three repetitions, milliseconds on 1000-term polynomial expressions,
independent symbol-to-symbol replacements; all outputs structurally identical.

| Method | 2 rules | 32 rules |
|---|---:|---:|
| ordinary subs | 40.72 | 249.02 |
| evaluate(False) subs + recursive constructor touch | 39.68 | 196.15 |
| xreplace | 17.86 | 16.68 |
| evaluate(False) xreplace + touch | 24.45 | 23.35 |

Deferring evaluation is not the main speed opportunity; removing repeated
traversals/constructors is. Native representation can perform the mathematics
without building intermediate expressions.

## Regression witnesses (current behavior, not a proposed committed test)

```python
from sympy import S, symbols
x, y, z, t = symbols('x y z t')
e = (x - 1)/(y - 2)
assert e.subs([(x, 1), (y, 2)]) == 0
assert e.subs([(y, 2), (x, 1)]) is S.NaN
assert e.subs({x: 1, y: 2}) == 0   # current behavior, proposed change
assert e.subs({x: 1, y: 2}, simultaneous=True) is S.NaN
f = (x - z)/(y - t)
assert f.subs({x: z, y: t}) == 0   # current behavior, proposed change
assert f.subs({x: z, y: t}, simultaneous=True) is S.NaN
```

No production files, remote project files or public API were changed.
