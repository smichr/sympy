"""Experimental parity invariants from disjoint row stars and column pairs.

No distinguished entry values or original row/column labels are required.
A mismatch is a non-equivalence certificate; agreement proves nothing.
"""
from collections import defaultdict
from random import Random
from time import perf_counter


def masks(vectors):
    result = []
    for vector in vectors:
        d = defaultdict(int)
        for i, value in enumerate(vector):
            d[value] |= 1 << i
        result.append(d)
    return result


def stars(vectors, value, pairs=False):
    """Nonempty supports must be disjoint stars of the requested sizes."""
    seen = 0
    groups = []
    for d in vectors:
        bits = d.get(value, 0)
        if not bits:
            continue
        size = bits.bit_count()
        if bits & seen or (size != 2 if pairs else size < 2):
            return []
        seen |= bits
        groups.append(bits)
    return groups


def parity(groups, pairs, columns, link):
    """Return the global parity, or None if the assumptions fail."""
    supports = []
    for bits in pairs:
        i = (bits & -bits).bit_length() - 1
        j = bits.bit_length() - 1
        supports.append((columns[i].get(link, 0), columns[j].get(link, 0)))
    degrees = [0]*len(pairs)
    total = 0
    for group in groups:
        odd = 0
        active = False
        for i, (u, v) in enumerate(supports):
            u, v = u & group, v & group
            if not (u | v):
                continue
            if u & v or u | v != group:
                return None
            active = True
            degrees[i] += 1
            odd ^= v
        if not active or odd not in (0, group):
            return None
        total ^= bool(odd)
    if any(not d or d % 2 for d in degrees):
        return None
    return int(total)


def fingerprints(a):
    """Map (row-star value, column-pair value, link value) to parity."""
    rows, cols = masks(a), masks(zip(*a))
    values = set().union(*(d.keys() for d in rows))
    pillars = [(v, g) for v in values if (g := stars(cols, v))]
    planks = [(v, g) for v in values if (g := stars(rows, v, pairs=True))]
    result = {}
    for p, groups in pillars:
        for q, pairs in planks:
            if p == q:
                continue
            for link in values - {p, q}:
                invariant = parity(groups, pairs, cols, link)
                if invariant is not None:
                    result[p, q, link] = invariant
    return result


def main():
    from boomat_hard import cases, permute

    rng = Random(0)
    print('case fingerprint-A fingerprint-B result ms')
    for name, a, b, expected in cases(0):
        a, b = permute(a, rng), permute(b, rng)
        start = perf_counter()
        x, y = fingerprints(a), fingerprints(b)
        elapsed = (perf_counter() - start)*1000
        assert x == fingerprints(permute(a, rng))
        assert y == fingerprints(permute(b, rng))
        reject = x != y
        assert not (reject and expected), name
        if name.startswith('parity-'):
            assert reject != expected, name
        print(name, x, y, 'reject' if reject else 'undecided',
              round(elapsed, 3), flush=True)
    for _ in range(1000):
        m, n = rng.randint(1, 8), rng.randint(1, 8)
        a = tuple(tuple(rng.randrange(4) for _ in range(n)) for _ in range(m))
        assert fingerprints(a) == fingerprints(permute(a, rng))
    print('1000 random permutation invariance checks passed')


if __name__ == '__main__':
    main()
