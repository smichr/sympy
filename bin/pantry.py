"""Experiment with degree in an explicit symbol using existing factor tools.

Run python bin/pantry.py from the repository root. None means undecided.
The experiment deliberately leaves SymPy's public degree function alone.
"""
from pathlib import Path
from random import Random
import sys
from timeit import repeat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sympy import Expr, Poly, S, sin, symbols, sympify
from sympy.core.exprtools import _decompose_exprs, factor_terms, gcd_terms


def probe(expr, gen, *, retry=gcd_terms):
    """Try a unique maximal term, optionally retrying once after factoring."""
    expr = sympify(expr)
    if not (isinstance(expr, Expr) and gen.is_Symbol and gen.is_commutative
            and expr.is_commutative):
        return None
    if expr.is_Rational:
        return S.NegativeInfinity if expr == 0 else S.Zero

    (terms,), bases = _decompose_exprs([expr], is_coeff=lambda a: a.is_Rational)
    degrees = {}
    for base in bases:
        if base.is_Symbol:
            degrees[base] = int(base == gen)
        elif base.is_Add:
            # Require an actual polynomial in independent symbols. A hidden
            # generator such as x + 1 could otherwise mask cancellation.
            p = base.as_poly(expand=False)
            if (p is None or p.is_zero or not (p.domain.is_ZZ or p.domain.is_QQ)
                    or not all(g.is_Symbol for g in p.gens)):
                return None
            degrees[base] = p.degree(gen) if gen in p.gens else 0
        else:
            return None

    best = -1
    tied = False
    for coeffs, powers in terms:
        if any(c == 0 for c in coeffs):
            return None
        d = 0
        for base, (pos, neg) in powers.items():
            if neg:
                return None
            d += pos*degrees[base]
        if d > best:
            best, tied = d, False
        elif d == best:
            tied = True

    if not tied:
        return S(best)
    if retry is not None:
        reduced = retry(expr)
        if reduced != expr:
            return probe(reduced, gen, retry=None)
    return None


def check(x, y):
    n = 10000
    a = (x + 1)**n
    assert probe(x*a, x) == n + 1
    assert probe(x*a - (x + 1)**(n + 1), x, retry=None) is None
    assert probe(x*a - (x + 1)**(n + 1), x) == n
    assert probe(a - x**n, x) is None
    assert probe((x + y)**n, x) == n
    assert probe((x + y)**n, y) == n
    assert probe((x + (x + 1)**2)**3, x) is None
    assert probe(x*((y + 1)**2 - y**2 - 2*y - 1) + 1, x) is None
    assert probe(x*(y/(y + 1) + 1/(y + 1) - 1) + 1, x) is None
    assert probe(x**-1, x) is None
    assert probe(sin(x), x) is None
    assert probe(0, x) == S.NegativeInfinity

    rng = Random(6322)
    pool = [x, y, x + 1, x - 1, x + y, x*y + 1, x**2 - y, 2*x + 3*y]
    strategies = (None, gcd_terms, factor_terms)
    answered = [set() for _ in strategies]
    for i in range(500):
        a, b, c = rng.sample(pool, 3)
        n, m = rng.randrange(1, 5), rng.randrange(1, 4)
        f = rng.choice([a**n*b**m, a**n*b**m + c**n, a**n*(b + c),
                        a**n*b - a**n*c, a**n*b - a**(n + 1)])
        for gen in (x, y):
            expected = Poly(f, gen).degree()
            for retry, hits in zip(strategies, answered):
                d = probe(f, gen, retry=retry)
                if d is not None:
                    assert d == expected, (f, gen, d, expected)
                    hits.add((i, gen))
    direct, gcd, factor = answered
    print(f'Of 1000 queries, {len(direct)} answered directly')
    print(f'Extra answers with gcd_terms: {len(gcd - direct)}, '
          f'factor_terms: {len(factor - direct)}, '
          f'different coverage: {len(gcd ^ factor)}')


def bench(x, y):
    print('Microseconds per call, best of three batches of 30')
    print('case                     n   direct  with gcd  with factor   results')
    for n in (550, 551, 10000):
        a = (x + 1)**n
        for name, f in [('product', x*a), ('dominant', x*a + y*x**n),
                        ('common factor', x*a - (x + 1)**(n + 1)),
                        ('unresolved tie', a - x**n)]:
            times, results = [], []
            for retry in (None, gcd_terms, factor_terms):
                def run(f=f, retry=retry):
                    return probe(f, x, retry=retry)
                results.append(run())
                t = min(repeat(run, number=30, repeat=3))/30
                times.append(f'{t*1e6:8.1f}')
            print(f'{name:20} {n:5}', *times, results)


if __name__ == '__main__':
    x, y = symbols('x y')
    check(x, y)
    bench(x, y)
