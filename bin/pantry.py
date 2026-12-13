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
from sympy.core.sorting import ordered
from sympy.core.exprtools import _decompose_exprs, gcd_terms


def leading_match(contenders, polys, gen):
    """Return how the largest monomial survives, or None if signs conflict."""
    # Use one lex order for all bases, even when their Poly.gens differ.
    others = {s for _, powers in contenders for base in powers
              for s in (polys[base].gens if base in polys else (base,))}
    others.discard(gen)
    rank = {g: i for i, g in enumerate([gen, *ordered(others)])}
    leads = {}
    best = None
    signs = set()
    tied = False
    for coeffs, powers in contenders:
        key = [0]*len(rank)
        negative = sum(1 for c in coeffs if c.is_negative)
        for base, (n, _) in powers.items():
            if base not in polys:
                key[rank[base]] += n
                continue
            if base not in leads:
                p = polys[base]
                indices = [rank[g] for g in p.gens]
                order = sorted(range(len(indices)), key=indices.__getitem__)
                m, c = max(p.terms(), key=lambda t: tuple(t[0][i] for i in order))
                leads[base] = list(zip(indices, m)), c.is_negative
            powers_of_base, neg = leads[base]
            for i, e in powers_of_base:
                key[i] += n*e
            if neg:
                negative += n
        if best is None or key > best:
            best = key
            signs = {negative % 2}
            tied = False
        elif key == best:
            signs.add(negative % 2)
            tied = True

    if len(signs) == 1:
        return 'sign' if tied else 'lex'
    return None


def probe(expr, gen, *, retry=gcd_terms, lex=None, trace=None):
    """Try lex='before' or 'after' to break degree ties around one GCD retry."""
    expr = sympify(expr)
    if not (isinstance(expr, Expr) and gen.is_Symbol and gen.is_commutative
            and expr.is_commutative):
        return None
    if expr.is_Rational:
        return S.NegativeInfinity if expr == 0 else S.Zero

    (terms,), bases = _decompose_exprs([expr], is_coeff=lambda a: a.is_Rational)
    degrees = {}
    polys = {}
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
            polys[base] = p
            degrees[base] = p.degree(gen) if gen in p.gens else 0
        else:
            return None

    best = -1
    contenders = []
    for coeffs, powers in terms:
        if any(c == 0 for c in coeffs):
            return None
        d = 0
        for base, (pos, neg) in powers.items():
            if neg:
                return None
            d += pos*degrees[base]
        if d > best:
            best = d
            contenders = [(coeffs, powers)]
        elif d == best:
            contenders.append((coeffs, powers))

    if len(contenders) == 1:
        return S(best)
    stages = ('gcd', 'lex') if lex == 'after' else ('lex', 'gcd')
    for stage in stages:
        if stage == 'lex' and lex:
            reason = leading_match(contenders, polys, gen)
            if reason:
                if trace is not None:
                    trace.append(reason)
                return S(best)
        if stage == 'gcd' and retry is not None:
            if trace is not None:
                trace.append('gcd')
            reduced = retry(expr)
            if reduced != expr:
                d = probe(reduced, gen, retry=None, lex=lex, trace=trace)
                if d is not None:
                    return d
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

    z = symbols('z')
    for mode in ('before', 'after'):
        for f, g, expected in [
            (y**2*(x - 1)**n - (x + y)**n, x, n),
            ((2*x + y)**n + (3*x + z)**n, x, n),
            ((1 - x)**(n + 1) - x**(n + 1), x, n + 1),
            ((1 - x)**(n + 1) + x**(n + 1), x, None),
            (a - x**n, x, None),
            ((x + y**2)**3 - (x + y)**3, x, None),
            ((x + y**2)**3 - (x + y)**3, y, 6),
            (x*a - (x + 1)**(n + 1), x, n),
        ]:
            assert probe(f, g, lex=mode) == expected, (f, g, mode)


def sample(x, y):
    rng = Random(6322)
    pool = [x, y, x + 1, x - 1, x + y, x*y + 1, x**2 - y, 2*x + 3*y]
    for _ in range(500):
        a, b, c = rng.sample(pool, 3)
        n, m = rng.randrange(1, 5), rng.randrange(1, 4)
        f = rng.choice([a**n*b**m, a**n*b**m + c**n, a**n*(b + c),
                        a**n*b - a**n*c, a**n*b - a**(n + 1)])
        for gen in (x, y):
            yield f, gen


def signed_sample(x, y, z):
    """Ties, opposite signs and common factors in three variables."""
    rng = Random(317)
    for _ in range(50):
        a, b, c = rng.sample([x, y, z], 3)
        n = rng.randrange(2, 6)
        b *= rng.randint(1, 5)
        c *= rng.randint(1, 5)
        t = (a*b + c)**n
        for f in [t - (a*b - c)**n, t + (a*b - c)**n,
                  t - (a*c + b)**n, t*(a - b) - t*(a + c),
                  t/2 - (c - a*b)**n/3]:
            for gen in (x, y, z):
                yield f, gen


strategies = {
    'direct': dict(retry=None),
    'gcd': {},
    'lex only': dict(lex='before', retry=None),
    'lex first': dict(lex='before'),
    'gcd first': dict(lex='after'),
}


def compare(cases):
    expected = [Poly(f, gen).degree() for f, gen in cases]
    print('strategy    solved   lex  sign  gcd calls  batch ms')
    for name, options in strategies.items():
        hits = 0
        trace = []
        for (f, gen), degree in zip(cases, expected):
            d = probe(f, gen, trace=trace, **options)
            if d is not None:
                assert d == degree, (name, f, gen, d, degree)
                hits += 1

        def batch(options=options):
            for f, gen in cases:
                probe(f, gen, **options)

        ms = min(repeat(batch, number=1, repeat=3))*1000
        print(f"{name:10} {hits:7} {trace.count('lex'):5} {trace.count('sign'):5}"
              f" {trace.count('gcd'):10} {ms:9.1f}")


def bench(x, y):
    print('Microseconds per call, best of three batches of 30')
    print('case                    n', *(f'{s:>10}' for s in strategies))
    for n in (550, 551, 10000):
        a = (x + 1)**n
        for name, f in [('product', x*a), ('dominant', x*a + y*x**n),
                        ('unique monomial', y**2*a - (x + y)**n),
                        ('same sign', a + (x + y)**n),
                        ('common factor', x*a - (x + 1)**(n + 1)),
                        ('unresolved tie', a - x**n)]:
            times = []
            for options in strategies.values():
                def run(f=f, options=options):
                    return probe(f, x, **options)
                t = min(repeat(run, number=30, repeat=3))/30
                times.append(f'{t*1e6:10.1f}')
            print(f'{name:19} {n:5}', *times)


if __name__ == '__main__':
    x, y = symbols('x y')
    check(x, y)
    print('Original sample (1000)')
    compare(list(sample(x, y)))
    print('Signed sample (750)')
    compare(list(signed_sample(x, y, symbols('z'))))
    bench(x, y)
