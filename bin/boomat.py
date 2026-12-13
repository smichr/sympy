"""Experimental matching under independent row and column permutations.

Inputs are nonempty rectangular sequences of hashable entries with
structural equality. No public SymPy API is proposed here.
"""
from collections import Counter, defaultdict
from itertools import permutations, product
from random import Random
from time import perf_counter


def histogram(row):
    return frozenset(Counter(row).items())


def masks(keys):
    groups = defaultdict(int)
    for i, key in enumerate(keys):
        groups[key] |= 1 << i
    return groups


def match(a, b, *, ordering='fewest', stats=None, limit=None):
    """Return (rows, cols) with a[i][j] == b[rows[i]][cols[j]], or None."""
    a, b = tuple(map(tuple, a)), tuple(map(tuple, b))
    if not a or not b or not a[0] or not b[0]:
        raise ValueError('expected nonempty matrices')
    m, n = len(a), len(a[0])
    if any(len(r) != n for r in a) or any(len(r) != len(b[0]) for r in b):
        raise ValueError('expected rectangular matrices')
    if (m, n) != (len(b), len(b[0])):
        return None
    ac, bc = tuple(zip(*a)), tuple(zip(*b))
    ar, br = masks(map(histogram, a)), masks(map(histogram, b))
    if ar.keys() != br.keys() or any(
            u.bit_count() != br[h].bit_count() for h, u in ar.items()):
        return None
    blocks = [(u, br[h]) for h, u in ar.items()]
    ah, bh = list(map(histogram, ac)), list(map(histogram, bc))
    if Counter(ah) != Counter(bh):
        return None
    candidates = defaultdict(list)
    for j, h in enumerate(bh):
        candidates[h].append(j)
    ca, cb = list(map(masks, ac)), list(map(masks, bc))
    t = perf_counter()
    order = column_order(ac, ca, [len(candidates[h]) for h in ah],
                         list(ar.values()), ordering)
    if stats is not None:
        stats['ordering_time'] = perf_counter() - t
    cols = [None]*n
    calls = 0

    def search(k, blocks, used):
        nonlocal calls
        if stats is not None or limit is not None:
            if limit is not None and calls >= limit:
                raise SearchLimit
            calls += 1
            if stats is not None:
                stats['depth'][k] += 1
        if k == n:
            return blocks
        i = order[k]
        parts = [(u & mask, v, value) for u, v in blocks
                 for value, mask in ca[i].items()]
        seen = set()
        for j in candidates[ah[i]]:
            if used & (1 << j) or bc[j] in seen:
                continue
            seen.add(bc[j])
            if stats is not None:
                stats['attempts'] += 1
            new = []
            for u, v, value in parts:
                w = v & cb[j][value]
                if u.bit_count() != w.bit_count():
                    break
                if u:
                    new.append((u, w))
            else:
                cols[i] = j
                result = search(k + 1, new, used | (1 << j))
                if result is not None:
                    return result
        return None

    result = search(0, blocks, 0)
    if result is None:
        return None
    rows = [None]*m
    for u, v in result:
        while u:
            x, y = u & -u, v & -v
            rows[x.bit_length() - 1] = y.bit_length() - 1
            u ^= x
            v ^= y
    return tuple(rows), tuple(cols)


class SearchLimit(Exception):
    pass


def column_order(ac, ca, counts, blocks, strategy):
    """Choose a static source column order, without inspecting target matches."""
    order = list(range(len(ac)))
    if strategy == 'natural':
        return order
    if strategy == 'random':
        Random(0).shuffle(order)
        return order
    order.sort(key=counts.__getitem__)
    if strategy == 'fewest':
        return order
    if strategy not in ('overlap', 'split'):
        raise ValueError(strategy)
    covered = 0
    support = [sum(1 << i for i, v in enumerate(col) if v != 0)
               for col in ac] if strategy == 'overlap' else None
    result = []
    while order:
        size = counts[order[0]]
        choices = [i for i in order if counts[i] == size]
        if strategy == 'overlap':
            i = max(choices, key=lambda j: (support[j] & covered).bit_count())
            covered |= support[i]
        else:
            def score(j):
                return sum((u & mask).bit_count()**2 for u in blocks
                           for mask in ca[j].values())
            i = min(choices, key=score)
            blocks = [p for u in blocks for mask in ca[i].values()
                      if (p := u & mask)]
        result.append(i)
        order.remove(i)
    return result


def reference(a):
    """Exhaustive canonical representative for small ordered matrices."""
    return min(tuple(zip(*sorted(zip(*p)))) for p in set(permutations(a)))


def verify(a, b, result):
    r, c = result
    assert sorted(r) == list(range(len(a)))
    assert sorted(c) == list(range(len(a[0])))
    assert tuple(tuple(b[i][j] for j in c) for i in r) == a


def permute(a, rng):
    r = rng.sample(range(len(a)), len(a))
    c = rng.sample(range(len(a[0])), len(a[0]))
    return tuple(tuple(a[i][j] for j in c) for i in r)


def signature(a):
    return (histogram(map(histogram, a)), histogram(map(histogram, zip(*a))))


def experiment(m, n, alphabet, rng):
    reps = set()
    for flat in product(alphabet, repeat=m*n):
        a = tuple(flat[i:i+n] for i in range(0, m*n, n))
        reps.add(reference(a))
    groups = defaultdict(list)
    pairs = [(a, permute(a, rng)) for a in sorted(reps)]
    for a in sorted(reps):
        groups[signature(a)].append(a)
    negatives = [(a, b) for group in groups.values()
                 for i, a in enumerate(group) for b in group[:i]]
    for cases, equivalent in ((pairs, True), (negatives, False)):
        t = perf_counter()
        for a, b in cases:
            result = match(a, b)
            assert (result is not None) == equivalent
            if equivalent:
                verify(a, b, result)
        print((m, n, len(alphabet)), equivalent, len(cases),
              perf_counter() - t, flush=True)


def cycle(n, split=False):
    k = n//2
    return tuple(tuple(int(j == i or j == (
        (i//k)*k + (i+1)%k if split else (i+1)%n))
        for j in range(n)) for i in range(n))


def ordering_experiment():
    rng = Random(0)
    cases = []
    for n in (12, 16, 20, 24):
        a, b = cycle(n), cycle(n, split=True)
        p = list(range(0, n, 2)) + list(range(1, n, 2))
        cases.extend([
            (f'cycle-{n}', a, b, False),
            (f'even-odd-{n}', tuple(tuple(row[j] for j in p) for row in a), b, False),
            (f'shuffled-cycle-{n}', permute(a, rng), permute(b, rng), False),
            (f'positive-cycle-{n}', permute(a, rng), permute(a, rng), True),
        ])
    for n in (12, 20):
        a, b = [tuple(tuple(int((j-i) % n in offsets) for j in range(n))
                      for i in range(n)) for offsets in ((0, 1, 2), (0, 1, 3))]

        def loop4(a):
            return sum(k*(k-1)//2 for i, r in enumerate(a) for s in a[:i]
                       if (k := sum(x*y for x, y in zip(r, s))))

        assert loop4(a) != loop4(b)
        cases.append((f'connected-{n}', permute(a, rng), permute(b, rng), False))
    for m, n, density in ((20, 20, .5), (30, 16, .15), (20, 20, .1)):
        a = tuple(tuple(int(rng.random() < density) for j in range(n))
                  for i in range(m))
        cases.append((f'positive-{m}x{n}-{density}', a, permute(a, rng), True))
    a = tuple(tuple(int(j in term) for j in range(12)) for term in
              sorted({tuple(sorted(rng.sample(range(12), 3))) for _ in range(30)}))
    cases.append(('anf-positive', a, permute(a, rng), True))
    a = tuple(tuple((i//2 + j//2) % 3 for j in range(12)) for i in range(12))
    cases.append(('duplicates-positive', a, permute(a, rng), True))
    print('case strategy status calls attempts ordering_ms total_ms depth')
    for name, a, b, expected in cases:
        for strategy in ('natural', 'fewest', 'random', 'overlap', 'split'):
            stats = dict(depth=Counter(), attempts=0, ordering_time=0.)
            t = perf_counter()
            try:
                result = match(a, b, ordering=strategy, stats=stats, limit=50000)
            except SearchLimit:
                status = 'cutoff'
            else:
                assert (result is not None) == expected
                if expected:
                    verify(a, b, result)
                status = 'match' if expected else 'reject'
            elapsed = perf_counter() - t
            d = stats['depth']
            print(name, strategy, status, sum(d.values()), stats['attempts'],
                  round(stats['ordering_time']*1000, 3), round(elapsed*1000, 3),
                  ','.join(str(d[k]) for k in range(max(d, default=-1)+1)), flush=True)


if __name__ == '__main__':
    import sys

    if '--ordering' in sys.argv:
        ordering_experiment()
        sys.exit()
    rng = Random(0)
    for m, n, s in [(3, 3, 2), (3, 3, 3), (4, 4, 2)]:
        experiment(m, n, range(s), rng)
    for _ in range(400):
        m, n = rng.randint(1, 5), rng.randint(1, 5)
        a = tuple(tuple(rng.choice((-1, 0, 1)) for j in range(n))
                  for i in range(m))
        b = permute(a, rng) if rng.randrange(2) else tuple(
            tuple(rng.choice((-1, 0, 1)) for j in range(n)) for i in range(m))
        result = match(a, b)
        assert (result is not None) == (reference(a) == reference(b))
        if result is not None:
            verify(a, b, result)
    print('400 rectangular comparisons passed', flush=True)
    for n in (6, 8, 12, 20, 40):
        a, b = cycle(n), cycle(n, split=True)
        t = perf_counter()
        assert match(a, b) is None
        print('cycle', n, perf_counter() - t, flush=True)
