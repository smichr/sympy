"""Experimental matrix fingerprints under independent row/column permutations.

Run directly to compare against an exhaustive reference on small matrices.
Entries must be exact, ordered numbers; inputs are nonempty rectangular
sequences of rows. No public SymPy API is proposed here.
"""
from collections import Counter
from itertools import permutations, product


def transpose(a):
    return tuple(zip(*a))


def matvec(a, v):
    return tuple(sum(x*y for x, y in zip(row, v)) for row in a)


def krylov(a):
    """Column fingerprints: coefficients of (A.T*A + lambda*I)^-1*A.T*1,
    with alternating signs omitted. Cayley-Hamilton bounds the sequence.
    """
    t = transpose(a)
    v = tuple(map(sum, t))
    fp = tuple(() for _ in t)
    for _ in t:
        fp = tuple(f + (x,) for f, x in zip(fp, v))
        if len(set(fp)) == len(t):
            break
        v = matvec(t, matvec(a, v))
    return fp


def colors(keys):
    """Assign consecutive, permutation-independent class labels."""
    keys = tuple(keys)
    labels = {k: i for i, k in enumerate(sorted(set(keys)))}
    return tuple(labels[k] for k in keys)


def refine(a, r, c):
    """Refine each side by sums against opposite-side class indicators."""
    t = transpose(a)

    def step(a, own, other):
        keys = []
        for row, old in zip(a, own):
            sums = [0]*(max(other) + 1)
            for x, label in zip(row, other):
                sums[label] += x
            keys.append((old, tuple(sums)))
        return colors(keys)

    while True:
        rr, cc = step(a, r, c), step(t, c, r)
        if (rr, cc) == (r, c):
            return r, c
        r, c = rr, cc


def loop4(a):
    """Row fingerprints: count and total edge-product weight of 4-cycles.

    A nonzero entry represents an edge. For binary matrices the two
    values agree. Each pair of rows contributes to both endpoints.
    """
    counts = [0]*len(a)
    weights = [0]*len(a)
    for i, row in enumerate(a):
        for j in range(i):
            n = 0
            total = weight = 0
            for x, y in zip(row, a[j]):
                p = x*y
                if p:
                    n += 1
                    weight += total*p
                    total += p
            count = n*(n - 1)//2
            counts[i] += count
            counts[j] += count
            weights[i] += weight
            weights[j] += weight
    return tuple(zip(counts, weights))


def ordered_if_resolved(a, r, c):
    """Return a canonical representative or None if nonidentical ties remain."""
    for rows, labels in ((a, r), (transpose(a), c)):
        seen = {}
        for row, label in zip(rows, labels):
            if seen.setdefault(label, row) != row:
                return None
    rows = sorted(range(len(r)), key=r.__getitem__)
    cols = sorted(range(len(c)), key=c.__getitem__)
    return tuple(tuple(a[i][j] for j in cols) for i in rows)


def reference(a):
    """Lexicographic minimum, independent of the fingerprint algorithm."""
    return min(transpose(sorted(transpose(p))) for p in set(permutations(a)))


def experiment(m, n, alphabet):
    """Count resolved matrices and orbits; check every representative."""
    orbits = {}
    counts = Counter()
    for flat in product(alphabet, repeat=m*n):
        a = tuple(flat[i:i+n] for i in range(0, m*n, n))
        target = reference(a)
        r0, c0 = colors(tuple(map(sum, a))), colors(tuple(map(sum, transpose(a))))
        zero = ordered_if_resolved(a, r0, c0)
        r, c = colors(krylov(transpose(a))), colors(krylov(a))
        first = ordered_if_resolved(a, r, c)
        rr, cc = refine(a, r, c)
        second = ordered_if_resolved(a, rr, cc)
        r4 = colors(zip(rr, loop4(a)))
        c4 = colors(zip(cc, loop4(transpose(a))))
        third = ordered_if_resolved(a, r4, c4)
        r4, c4 = refine(a, r4, c4)
        fourth = ordered_if_resolved(a, r4, c4)
        assert first is None or first == second
        assert second is None or second == third == fourth
        assert third is None or third == fourth
        assert fourth is None or reference(fourth) == target
        assert zero is None or zero == first
        outcome = (zero, first, second, third, fourth)
        assert orbits.setdefault(target, outcome) == outcome
        counts['total'] += 1
        counts['sums'] += zero is not None
        counts['krylov'] += first is not None
        counts['refined'] += second is not None
        counts['loop4'] += third is not None
        counts['loop4_refined'] += fourth is not None
    names = ('sums', 'krylov', 'refined', 'loop4', 'loop4_refined')
    return dict(counts), {
        'total': len(orbits),
        **{name: sum(x[i] is not None for x in orbits.values())
           for i, name in enumerate(names)},
    }


if __name__ == '__main__':
    for m, n, s in [(3, 3, 2), (3, 3, 3), (4, 4, 2)]:
        print((m, n, s), experiment(m, n, range(s)), flush=True)
