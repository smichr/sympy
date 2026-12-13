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


def match(a, b, *, ordering='fewest', stats=None, limit=None,
          propagate=False, refine=False, incremental=False, branching='static'):
    """Return (rows, cols) with a[i][j] == b[rows[i]][cols[j]], or None."""
    if branching not in ('static', 'column', 'both'):
        raise ValueError(branching)
    if branching != 'static' and not incremental:
        raise ValueError('dynamic branching requires incremental refinement')
    if sum(map(bool, (propagate, refine, incremental))) > 1:
        raise ValueError('choose one refinement mode')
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
    order = (column_order(ac, ca, [len(candidates[h]) for h in ah],
                          list(ar.values()), ordering)
             if branching == 'static' else None)
    if stats is not None:
        stats['ordering_time'] = perf_counter() - t
    if incremental:
        return _incremental_match(a, b, ac, bc, ca, cb, blocks, ah, bh, order,
                                  stats, limit, branching)
    if refine:
        return _refining_match(a, b, ac, bc, ca, cb, blocks, ah, bh, order,
                               stats, limit)
    if propagate:
        return _propagating_match(a, b, ac, bc, ca, cb, blocks, ah, bh, order,
                                  stats, limit)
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
                    if stats is not None:
                        stats['early_rejects'] = stats.get('early_rejects', 0) + 1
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


def _propagating_match(a, b, ac, bc, ca, cb, blocks, ah, bh, order,
                       stats, limit):
    """Refine opposite cells from each newly established singleton pair."""
    am, bm = masks(ah), masks(bh)
    columns = [(u, bm[h]) for h, u in am.items()]
    ra, rb = list(map(masks, a)), list(map(masks, b))
    calls = 0
    if stats is not None:
        stats.setdefault('propagated', 0)

    def split(cells, ma, mb):
        if ma.keys() != mb.keys():
            return None
        result = []
        for u, v in cells:
            for value, mask in ma.items():
                x, y = u & mask, v & mb[value]
                if x.bit_count() != y.bit_count():
                    return None
                if x:
                    result.append((x, y))
        return result

    def propagate(rows, cols, done_r, done_c):
        while True:
            for u, v in cols:
                if not (u & (u-1) or u & done_c):
                    done_c |= u
                    if stats is not None:
                        stats['propagated'] += 1
                    rows = split(rows, ca[u.bit_length()-1], cb[v.bit_length()-1])
                    if rows is None:
                        return None
                    break
            else:
                for u, v in rows:
                    if not (u & (u-1) or u & done_r):
                        done_r |= u
                        if stats is not None:
                            stats['propagated'] += 1
                        cols = split(cols, ra[u.bit_length()-1], rb[v.bit_length()-1])
                        if cols is None:
                            return None
                        break
                else:
                    return rows, cols, done_r, done_c

    def search(rows, cols, done_r, done_c, depth):
        nonlocal calls
        if limit is not None and calls >= limit:
            raise SearchLimit
        calls += 1
        if stats is not None:
            stats['depth'][depth] += 1
        state = propagate(rows, cols, done_r, done_c)
        if state is None:
            if stats is not None:
                stats['refine_rejects'] = stats.get('refine_rejects', 0) + 1
            return None
        rows, cols, done_r, done_c = state
        # All singleton rows have been propagated, so remaining column
        # cells contain identical columns. The converse also holds.
        if done_r.bit_count() == len(a) or done_c.bit_count() == len(ac):
            return rows, cols
        for i in order:
            bit = 1 << i
            if not bit & done_c:
                break
        for k, (u, v) in enumerate(cols):
            if bit & u:
                break
        seen = set()
        rest = v
        while rest:
            target = rest & -rest
            rest ^= target
            j = target.bit_length()-1
            if bc[j] in seen:
                continue
            seen.add(bc[j])
            if stats is not None:
                stats['attempts'] += 1
            new = cols[:k] + [(bit, target), (u ^ bit, v ^ target)] + cols[k+1:]
            result = search(rows, new, done_r, done_c, depth+1)
            if result is not None:
                return result
        return None

    def pairing(cells, n):
        result = [None]*n
        for u, v in cells:
            while u:
                x, y = u & -u, v & -v
                result[x.bit_length()-1] = y.bit_length()-1
                u ^= x
                v ^= y
        return tuple(result)

    result = search(blocks, columns, 0, 0, 0)
    if result is not None:
        rows, cols = result
        return pairing(rows, len(a)), pairing(cols, len(ac))


def _refining_match(a, b, ac, bc, ca, cb, blocks, ah, bh, order,
                    stats, limit):
    """Refine paired partitions by entry histograms until stable."""
    am, bm = masks(ah), masks(bh)
    columns = [(u, bm[h]) for h, u in am.items()]
    ra, rb = list(map(masks, a)), list(map(masks, b))
    calls = 0

    def signature(i, entries, splitters):
        if stats is not None:
            stats['histograms'] = stats.get('histograms', 0) + len(splitters)
        return tuple(frozenset((value, count) for value, mask in entries[i].items()
                               if (count := (mask & cell).bit_count()))
                     for cell in splitters)

    def refine(cells, splitters, ma, mb):
        if stats is not None:
            stats['refinements'] = stats.get('refinements', 0) + 1
        left, right = zip(*splitters)
        result = []
        for u, v in cells:
            groups = []
            for bits, entries, split in ((u, ma, left), (v, mb, right)):
                g = defaultdict(int)
                while bits:
                    bit = bits & -bits
                    bits ^= bit
                    key = signature(bit.bit_length()-1, entries, split)
                    g[key] |= bit
                groups.append(g)
            x, y = groups
            if x.keys() != y.keys() or any(
                    bits.bit_count() != y[key].bit_count() for key, bits in x.items()):
                return None
            result.extend((bits, y[key]) for key, bits in x.items())
        return result

    def search(rows, cols, depth):
        nonlocal calls
        if limit is not None and calls >= limit:
            raise SearchLimit
        calls += 1
        if stats is not None:
            stats['depth'][depth] += 1
        while True:
            size = len(rows), len(cols)
            rows = refine(rows, cols, ra, rb)
            if rows is not None:
                cols = refine(cols, rows, ca, cb)
            if rows is None or cols is None:
                if stats is not None:
                    stats['refine_rejects'] = stats.get('refine_rejects', 0) + 1
                return None
            if size == (len(rows), len(cols)):
                if len(rows) == len(a) or len(cols) == len(ac):
                    return rows, cols
                break
        unresolved = {i: k for k, (u, v) in enumerate(cols) if u & (u-1)
                      for i in range(len(ac)) if u & (1 << i)}
        i = next(i for i in order if i in unresolved)
        k = unresolved[i]
        u, v = cols[k]
        bit = 1 << i
        seen = set()
        while v:
            target = v & -v
            v ^= target
            j = target.bit_length()-1
            if bc[j] in seen:
                continue
            seen.add(bc[j])
            if stats is not None:
                stats['attempts'] += 1
            new = cols[:k] + [(bit, target), (u ^ bit, cols[k][1] ^ target)] + cols[k+1:]
            result = search(rows, new, depth+1)
            if result is not None:
                return result
        return None

    def pairing(cells, n):
        result = [None]*n
        for u, v in cells:
            while u:
                x, y = u & -u, v & -v
                result[x.bit_length()-1] = y.bit_length()-1
                u ^= x
                v ^= y
        return tuple(result)

    result = search(blocks, columns, 0)
    if result is not None:
        rows, cols = result
        return pairing(rows, len(a)), pairing(cols, len(ac))


def _incremental_match(a, b, ac, bc, ca, cb, blocks, ah, bh, order,
                       stats, limit, branching):
    """Refine only pending splitters, omitting a derivable largest child."""
    am, bm = masks(ah), masks(bh)
    columns = [(u, bm[h]) for h, u in am.items()]
    entries = ((list(map(masks, a)), list(map(masks, b))), (ca, cb))
    values = set().union(*(r.keys() for r in entries[0][0]))
    binary = len(values) == 2
    value = next(iter(values)) if binary else None
    calls = 0

    def count(key, n=1):
        if stats is not None:
            stats[key] = stats.get(key, 0) + n

    def smaller(cells):
        k = max(range(len(cells)), key=lambda k: cells[k][0].bit_count())
        return cells[:k] + cells[k+1:]

    def groups(bits, entries, splitter):
        result = defaultdict(int)
        count('histograms', bits.bit_count())
        while bits:
            bit = bits & -bits
            bits ^= bit
            m = entries[bit.bit_length()-1]
            if binary:
                key = (m.get(value, 0) & splitter).bit_count()
            else:
                key = frozenset((v, n) for v, mask in m.items()
                                if (n := (mask & splitter).bit_count()))
            result[key] |= bit
        return result

    def refine(rows, cols, work):
        cells = [rows, cols]
        pending = set(work)
        while work:
            item = work.pop()
            if item not in pending:
                continue
            pending.remove(item)
            axis, x, y = item
            other = 1-axis
            count('refinements')
            singleton = not x & (x-1)
            if singleton:
                ma = entries[axis][0][x.bit_length()-1]
                mb = entries[axis][1][y.bit_length()-1]
                if ma.keys() != mb.keys():
                    return None
                count('propagated')
            else:
                ma, mb = entries[other]
            new = []
            for u, v in cells[other]:
                if singleton:
                    children = []
                    for key, mask in ma.items():
                        count('mask_checks')
                        p, q = u & mask, v & mb[key]
                        if p.bit_count() != q.bit_count():
                            return None
                        if p:
                            children.append((p, q))
                else:
                    g, h = groups(u, ma, x), groups(v, mb, y)
                    if g.keys() != h.keys() or any(
                            p.bit_count() != h[key].bit_count() for key, p in g.items()):
                        return None
                    children = [(p, h[key]) for key, p in g.items()]
                new.extend(children)
                if len(children) > 1:
                    parent = (other, u, v)
                    # Replace a pending parent with ALL children. Otherwise
                    # its histogram follows from processed and pending splitters.
                    if parent in pending:
                        pending.remove(parent)
                        add = children
                    else:
                        add = smaller(children)
                    for p, q in add:
                        child = (other, p, q)
                        pending.add(child)
                        work.append(child)
            cells[other] = new
        return cells

    def search(rows, cols, work, depth):
        nonlocal calls
        if limit is not None and calls >= limit:
            raise SearchLimit
        calls += 1
        if stats is not None:
            stats['depth'][depth] += 1
        state = refine(rows, cols, work)
        if state is None:
            count('refine_rejects')
            return None
        rows, cols = state
        if len(rows) == len(a) or len(cols) == len(ac):
            return rows, cols
        if branching == 'static':
            axis = 1
            unresolved = {i: k for k, (u, v) in enumerate(cols) if u & (u-1)
                          for i in range(len(ac)) if u & (1 << i)}
            i = next(i for i in order if i in unresolved)
            k = unresolved[i]
            bit = 1 << i
        else:
            axes = (1,) if branching == 'column' else (0, 1)
            _, _, axis, k = min(
                (u.bit_count(), (len(ac), len(a))[axis], axis, k)
                for axis in axes for k, (u, v) in enumerate((rows, cols)[axis])
                if u & (u-1))
            u, v = (rows, cols)[axis][k]
            bit = u & -u
        cells = (rows, cols)[axis]
        u, v = cells[k]
        vectors = (b, bc)[axis]
        seen = set()
        rest = v
        while rest:
            target = rest & -rest
            rest ^= target
            j = target.bit_length()-1
            if vectors[j] in seen:
                continue
            seen.add(vectors[j])
            count('attempts')
            count('row_guesses' if axis == 0 else 'col_guesses')
            new = cells[:k] + [(bit, target), (u ^ bit, v ^ target)] + cells[k+1:]
            r, c = (new, cols) if axis == 0 else (rows, new)
            result = search(r, c, [(axis, bit, target)], depth+1)
            if result is not None:
                return result
        return None

    def pairing(cells, n):
        result = [None]*n
        for u, v in cells:
            while u:
                x, y = u & -u, v & -v
                result[x.bit_length()-1] = y.bit_length()-1
                u ^= x
                v ^= y
        return tuple(result)

    # Initial histograms already establish agreement on each whole axis.
    work = [(axis, u, v) for axis, cells in enumerate((blocks, columns))
            for u, v in smaller(cells)]
    result = search(blocks, columns, work, 0)
    if result is not None:
        rows, cols = result
        return pairing(rows, len(a)), pairing(cols, len(ac))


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


def experiment(m, n, alphabet, rng, **options):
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
            result = match(a, b, **options)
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


def ordering_experiment(propagation=False, refinement=False, incremental=False):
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
    if incremental:
        modes = [('overlap', 'none'), ('overlap', 'singleton'),
                 ('fewest', 'full'), ('fewest', 'incremental'),
                 ('overlap', 'incremental')]
    elif refinement:
        modes = [(s, p) for s in ('fewest', 'overlap')
                 for p in ('none', 'singleton', 'full')]
    elif propagation:
        modes = [(s, p) for s in ('fewest', 'overlap')
                 for p in ('none', 'singleton')]
    else:
        modes = [(s, 'none') for s in ('natural', 'fewest', 'random', 'overlap', 'split')]
    print('case strategy status calls attempts ordering_ms total_ms depth '
          'propagated refinements early_rejects refine_rejects histograms mask_checks')
    for name, a, b, expected in cases:
        for strategy, mode in modes:
            stats = dict(depth=Counter(), attempts=0, ordering_time=0., propagated=0)
            t = perf_counter()
            try:
                result = match(a, b, ordering=strategy, stats=stats, limit=50000,
                               propagate=mode == 'singleton', refine=mode == 'full',
                               incremental=mode == 'incremental')
            except SearchLimit:
                status = 'cutoff'
            else:
                assert (result is not None) == expected
                if expected:
                    verify(a, b, result)
                status = 'match' if expected else 'reject'
            elapsed = perf_counter() - t
            d = stats['depth']
            label = strategy + {'none': '', 'singleton': '+propagate',
                                'full': '+refine', 'incremental': '+incremental'}[mode]
            print(name, label, status, sum(d.values()), stats['attempts'],
                  round(stats['ordering_time']*1000, 3), round(elapsed*1000, 3),
                  ','.join(str(d[k]) for k in range(max(d, default=-1)+1)),
                  stats['propagated'], stats.get('refinements', 0),
                  stats.get('early_rejects', 0), stats.get('refine_rejects', 0),
                  stats.get('histograms', 0), stats.get('mask_checks', 0),
                  flush=True)


if __name__ == '__main__':
    import sys

    if '--ordering' in sys.argv:
        ordering_experiment()
        sys.exit()
    if '--propagation' in sys.argv:
        ordering_experiment(propagation=True)
        sys.exit()
    if '--refinement' in sys.argv:
        ordering_experiment(refinement=True)
        sys.exit()
    if '--incremental' in sys.argv:
        ordering_experiment(incremental=True)
        sys.exit()
    if '--check-both' in sys.argv:
        options = dict(incremental=True, branching='both')
    elif '--check-column' in sys.argv:
        options = dict(incremental=True, branching='column')
    elif '--check-incremental' in sys.argv:
        options = dict(incremental=True, ordering='fewest')
    elif '--check-refinement' in sys.argv:
        options = dict(refine=True, ordering='overlap')
    elif '--check-propagation' in sys.argv:
        options = dict(propagate=True, ordering='overlap')
    else:
        options = {}
    rng = Random(0)
    for m, n, s in [(3, 3, 2), (3, 3, 3), (4, 4, 2)]:
        experiment(m, n, range(s), rng, **options)
    for _ in range(400):
        m, n = rng.randint(1, 5), rng.randint(1, 5)
        a = tuple(tuple(rng.choice((-1, 0, 1)) for j in range(n))
                  for i in range(m))
        b = permute(a, rng) if rng.randrange(2) else tuple(
            tuple(rng.choice((-1, 0, 1)) for j in range(n)) for i in range(m))
        result = match(a, b, **options)
        assert (result is not None) == (reference(a) == reference(b))
        if result is not None:
            verify(a, b, result)
    print('400 rectangular comparisons passed', flush=True)
    for n in (6, 8, 12, 20, 40):
        a, b = cycle(n), cycle(n, split=True)
        t = perf_counter()
        assert match(a, b, **options) is None
        print('cycle', n, perf_counter() - t, flush=True)
