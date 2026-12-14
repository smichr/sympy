"""Enumerate matrices modulo independent row and column permutations.

Experimental, not part of SymPy's API. See sympy/sympy#23342.
Run `python work/umat.py --test` or `python work/umat.py --bench`.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement
from math import factorial, gcd
from time import perf_counter
from _matrix_match import _matrix_match


def _matrix(v, col=None):
    if hasattr(v, 'tolist'):
        v = v.tolist()
    v = list(v)
    if not v:
        return ()
    if isinstance(v[0], (list, tuple)):
        m = tuple(map(tuple, v))
    else:
        if not col or len(v) % col:
            raise ValueError('flat data requires a valid column count')
        m = tuple(tuple(v[i:i+col]) for i in range(0, len(v), col))
    if not m[0] or any(len(r) != len(m[0]) for r in m):
        raise ValueError('expected a nonempty rectangular matrix')
    return m


def _multiset_permutations(values):
    """Yield distinct permutations without materializing duplicates."""
    counts = Counter(values)
    path = []
    def visit():
        if len(path) == len(values):
            yield tuple(path)
            return
        for x in counts:
            if counts[x]:
                counts[x] -= 1
                path.append(x)
                yield from visit()
                path.pop()
                counts[x] += 1
    yield from visit()


def canonical(m):
    """Reference canonical form: exhaust distinct row and column permutations."""
    m = _matrix(m)
    if not m:
        return ()
    return min(tuple(zip(*c)) for r in _multiset_permutations(m)
               for c in _multiset_permutations(tuple(zip(*r))))


def unique_matrices(n, m, v):
    """Slow exhaustive reference generator for one multiset."""
    v = tuple(v)
    if n < 1 or m < 1 or len(v) != n*m:
        raise ValueError('invalid shape or data length')
    for p in _multiset_permutations(v):
        a = _matrix(p, m)
        if a == canonical(a):
            yield a


def _partitions(n, lo=1):
    if not n:
        yield ()
    for k in range(lo, n+1):
        for p in _partitions(n-k, k):
            yield (k,) + p


def _cycle_index(n):
    for p in _partitions(n):
        c = Counter(p)
        d = 1
        for k, v in c.items():
            d *= k**v * factorial(v)
        yield Fraction(1, d), c


def nM(r, c, s):
    """Burnside count for r x c matrices over s distinct entries."""
    if min(r, c, s) < 0:
        raise ValueError('expected nonnegative integers')
    count = sum(a*b*s**sum(gcd(i, j)*u*v
                           for i, u in p.items() for j, v in q.items())
                for a, p in _cycle_index(r) for b, q in _cycle_index(c))
    assert count.denominator == 1
    return int(count)


def signature(m):
    """Permutation-invariant multisets of row and column histograms."""
    def axis(vectors):
        return frozenset(Counter(frozenset(Counter(v).items())
                                 for v in vectors).items())
    return axis(m), axis(zip(*m))


def umat(v, col=None, *, method='match'):
    """Return one representative per orbit for the specified multiset.

    `method='canonical'` uses the historical exhaustive canonicalization;
    `method='match'` uses signatures and B5's exact permutation matcher.
    The match representatives need not be lexicographically canonical.
    Both methods return list-of-list matrices as in the original umat.
    """
    if method not in ('match', 'canonical'):
        raise ValueError('unknown method')
    m = _matrix(v, col)
    if not m:
        return []
    r, c = len(m), len(m[0])
    counts = Counter(x for row in m for x in row)
    fill = max(counts, key=lambda x: (counts[x], x))
    add = [x for x in sorted(counts) if x != fill for _ in range(counts[x])]
    start = [fill]*(r*c)
    if add:
        start[0] = add.pop(0)
    initial = _matrix(start, c)
    reps = [canonical(initial) if method == 'canonical' else initial]
    for x in add:
        bins = defaultdict(list)
        seen = set()
        for a in reps:
            for i, row in enumerate(a):
                for j, val in enumerate(row):
                    if val != fill:
                        continue
                    b = a[:i] + (row[:j] + (x,) + row[j+1:],) + a[i+1:]
                    if b in seen:
                        continue
                    seen.add(b)
                    if method == 'canonical':
                        key = canonical(b)
                        if key not in bins:
                            bins[key].append(key)
                    else:
                        group = bins[signature(b)]
                        if not any(_matrix_match(b, old) is not None for old in group):
                            group.append(b)
        reps = [a for group in bins.values() for a in group]
    return [[list(row) for row in a] for a in reps]


def _cases(r, c, s):
    return combinations_with_replacement(range(s), r*c)


def test():
    """Compare actual orbit sets, not just counts, with brute force."""
    for r, c, s in [(2, 3, 2), (2, 2, 3), (3, 3, 3)]:
        total = 0
        for v in _cases(r, c, s):
            got = umat(v, c)
            keys = {canonical(a) for a in got}
            expected = {_matrix(a) for a in umat(v, c, method='canonical')}
            assert len(got) == len(keys) and keys == expected, (r, c, v)
            total += len(got)
        assert total == nM(r, c, s)
        print(f'{r}x{c}, {s} values: {total} orbits; both methods agree')
    total = sum(len(umat(v, 4)) for v in _cases(4, 4, 2))
    assert total == nM(4, 4, 2)
    print(f'4x4, 2 values: {total} orbits; Burnside count agrees')
    assert set(unique_matrices(2, 3, [0, 0, 0, 0, 1, 1])) == {
        canonical(a) for a in umat([0, 0, 0, 0, 1, 1], 3)}


def bench():
    for r, c, s in [(3, 3, 3), (4, 4, 2)]:
        timings = {}
        for method in ('canonical', 'match'):
            t = perf_counter()
            total = sum(len(umat(v, c, method=method)) for v in _cases(r, c, s))
            timings[method] = perf_counter()-t
            assert total == nM(r, c, s)
        print(f'{r}x{c}, {s} values: {total} orbits; '
              f'canonical {timings["canonical"]:.3f}s, '
              f'match {timings["match"]:.3f}s, '
              f'{timings["canonical"]/timings["match"]:.2f}x')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--bench', action='store_true')
    args = parser.parse_args()
    if args.test or not args.bench:
        test()
    if args.bench:
        bench()
