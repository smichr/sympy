"""Structured isomorphism stress tests for the incremental BOOMAT matcher.

Negative cases have independent mathematical certificates. The parity
construction is CFI-inspired, not a reproduction of a published benchmark.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations, product
from random import Random
from time import perf_counter

from boomat import match, permute, signature, verify, SearchLimit


def incidence(n, edges):
    return tuple(tuple(int(i in e) for e in edges) for i in range(n))


def clique4(n, edges):
    edges = set(edges)
    return sum(all(e in edges for e in combinations(q, 2))
               for q in combinations(range(n), 4))


def regular_graphs():
    points = list(product(range(4), repeat=2))
    pairs = list(combinations(range(16), 2))
    rook = [e for e in pairs if sum(x == y for x, y in
                                   zip(points[e[0]], points[e[1]])) == 1]
    steps = {(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)}
    shrikhande = [e for e in pairs if tuple((x-y) % 4 for x, y in
                  zip(points[e[0]], points[e[1]])) in steps]
    assert clique4(16, rook) == 8 and clique4(16, shrikhande) == 0
    yield 'rook-shrikhande', incidence(16, rook), incidence(16, shrikhande)
    points = list(combinations(range(8), 2))
    pairs = list(combinations(range(28), 2))
    switch = {i for i, (x, y) in enumerate(points) if x % 2 == 0 and y == x+1}
    triangular = [e for e in pairs if set(points[e[0]]) & set(points[e[1]])]
    edges = set(triangular)
    chang = [e for e in pairs if (e in edges) ^ ((e[0] in switch) != (e[1] in switch))]
    assert clique4(28, triangular) != clique4(28, chang)
    yield 'triangular-chang', incidence(28, triangular), incidence(28, chang)


def plane(p):
    points = ([(1, x, y) for x, y in product(range(p), repeat=2)]
              + [(0, 1, x) for x in range(p)] + [(0, 0, 1)])
    return tuple(tuple(int(sum(x*y for x, y in zip(a, b)) % p == 0)
                       for b in points) for a in points)


def hadamard(n):
    return tuple(tuple(1-2*((i & j).bit_count() % 2) for j in range(1, n))
                 for i in range(1, n))


def latin(n, xor=False):
    square = tuple(tuple(i ^ j if xor else (i+j) % n for j in range(n))
                   for i in range(n))
    matrix = tuple(tuple(int(k == i) for k in range(n))
                   + tuple(2*int(k == j) for k in range(n))
                   + tuple(3*int(k == square[i][j]) for k in range(n))
                   for i in range(n) for j in range(n))
    return square, matrix


def intercalates(s):
    n = len(s)
    return sum(s[i][j] == s[k][l] and s[i][l] == s[k][j]
               for i, k in combinations(range(n), 2)
               for j, l in combinations(range(n), 2))


def cubic(n, rng):
    edges = {tuple(sorted((i, (i+1) % n))) for i in range(n)}
    while True:
        p = rng.sample(range(n), n)
        extra = {tuple(sorted(e)) for e in zip(p[::2], p[1::2])}
        if not edges & extra:
            return sorted(edges | extra)


def parity(n, edges, twist=False):
    """Even local assignments, with one edge endpoint flipped in the odd case.

    Marker 2 groups assignment rows by vertex. Marker 3 groups bit columns
    by edge. Any isomorphism induces a base incidence permutation and an
    optional flip for each edge. Each such flip changes two local parities,
    preserving their total parity; one twisted endpoint changes it by one.
    """
    m = len(edges)
    rows = []
    for v in range(n):
        incident = [j for j, e in enumerate(edges) if v in e]
        assert len(incident) == 3
        for bits in product((0, 1), repeat=3):
            if sum(bits) % 2:
                continue
            r = [0]*(2*m+n)
            r[2*m+v] = 2
            for j, bit in zip(incident, bits):
                bit ^= int(twist and j == 0 and v == edges[0][0])
                r[2*j+bit] = 1
            rows.append(tuple(r))
    for j in range(m):
        r = [0]*(2*m+n)
        r[2*j:2*j+2] = [3, 3]
        rows.append(tuple(r))
    return tuple(rows)


def cases(seed):
    rng = Random(seed)
    for name, a, b in regular_graphs():
        yield name+'-positive', a, a, True
        yield name+'-negative', a, b, False
    for p in (2, 3, 5, 7, 11):
        a = plane(p)
        yield f'plane-{p}', a, a, True
    for n in (16, 32, 64, 128):
        a = hadamard(n)
        yield f'hadamard-{n}-core', a, a, True
    for n in (4, 8, 16):
        s, a = latin(n)
        t, b = latin(n, xor=True)
        assert intercalates(s) != intercalates(t)
        yield f'latin-{n}-positive', a, a, True
        yield f'latin-{n}-negative', a, b, False
    for n in (4, 8, 12, 16, 24):
        e = cubic(n, rng)
        a, b = parity(n, e), parity(n, e, twist=True)
        yield f'parity-{n}-positive', a, a, True
        yield f'parity-{n}-negative', a, b, False


def main(seed=0, limit=5000):
    rng = Random(seed)
    print('case shape expected status calls guesses depth histograms masks ms', flush=True)
    for name, a, b, expected in cases(seed):
        assert signature(a) == signature(b)
        a, b = permute(a, rng), permute(b, rng)
        stats = dict(depth=Counter(), attempts=0)
        start = perf_counter()
        try:
            result = match(a, b, incremental=True, stats=stats, limit=limit)
        except SearchLimit:
            status = 'cutoff'
        else:
            assert (result is not None) == expected, name
            if expected:
                verify(a, b, result)
            status = 'match' if expected else 'reject'
        elapsed = (perf_counter()-start)*1000
        print(name, f'{len(a)}x{len(a[0])}', expected, status,
              sum(stats['depth'].values()), stats['attempts'],
              max(stats['depth'], default=0), stats.get('histograms', 0),
              stats.get('mask_checks', 0), round(elapsed, 3), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit', type=int, default=5000)
    args = parser.parse_args()
    main(args.seed, args.limit)
