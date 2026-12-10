"""Compare invariant choices of background for matrix canonicalization."""
from collections import Counter
from itertools import permutations, product
from math import factorial, prod
from random import Random

from canmat_kernel import components, kernel_data, kernel_form, reference


def shifted(a, v):
    return tuple(tuple(x-v for x in row) for row in a)


def measures(a):
    """Max cycle rank, junctions, extra tied junctions, edges, max/sum work."""
    rank = junctions = ties = edges = peak = work = 0
    for nodes, adj in components(a):
        e = sum(len(adj[i]) for i in nodes)//2
        beta = e - len(nodes) + 1
        edges += e
        rank = max(rank, beta)
        if beta >= 2:
            _, _, cells = kernel_data(nodes, adj, len(a))
            junctions += sum(map(len, cells))
            ties += sum(len(c)-1 for c in cells)
            cost = prod(factorial(len(c)) for c in cells)
            peak = max(peak, cost)
            work += cost
    return rank, junctions, ties, edges, peak, work


CRITERIA = {
    'mode': (3,),
    'rank': (0, 1, 2, 3),
    'junctions': (1, 0, 2, 3),
    'ties': (2, 0, 1, 3),
    'work': (5, 4, 0, 1, 3),
    'peak': (4, 5, 0, 1, 3),
}


def choices(a):
    values = {x for row in a for x in row} | {0}
    return {v: measures(shifted(a, v)) for v in values}


def select(scores, criterion='work'):
    order = CRITERIA[criterion]
    return min(scores, key=lambda v: tuple(scores[v][i] for i in order)+(v,))


def background_form(a, budget=10000):
    """Choose an invariant background within budget, then restore it."""
    scores = choices(a)
    v = select(scores, 'peak')
    if budget is not None and scores[v][4] > budget:
        return None
    result = kernel_form(shifted(a, v), budget)
    return None if result is None else shifted(result, -v)


def orbit_representatives(m, n, s):
    seen = set()
    rp = list(permutations(range(m)))
    cp = list(permutations(range(n)))
    for flat in product(range(s), repeat=m*n):
        if flat in seen:
            continue
        a = tuple(flat[i:i+n] for i in range(0, m*n, n))
        for r in rp:
            for c in cp:
                seen.add(tuple(a[i][j] for i in r for j in c))
        yield a


def compare(matrices):
    stats = {k: Counter() for k in ('zero', *CRITERIA)}
    examples = {}
    n = 0
    for a in matrices:
        scores = choices(a)
        best = min(s[5] for s in scores.values())
        best_peak = min(s[4] for s in scores.values())
        n += 1
        for k, stat in stats.items():
            v = 0 if k == 'zero' else select(scores, k)
            score = scores[v]
            stat['optimal'] += score[5] == best
            stat['optimal_peak'] += score[4] == best_peak
            stat['work'] += score[5]
            stat['no_core_search'] += score[5] == 0
            stat['peak_le_4'] += score[4] <= 4
            stat['peak_max'] = max(stat['peak_max'], score[4])
            if score[5] > best and k not in examples:
                examples[k] = (a, scores, v)
    return n, {k: dict(v) for k, v in stats.items()}, examples


def verify(m, n, s):
    seen = {}
    for flat in product(range(s), repeat=m*n):
        a = tuple(flat[i:i+n] for i in range(0, m*n, n))
        target = reference(a)
        result = background_form(a, None)
        assert reference(result) == target
        assert seen.setdefault(target, result) == result
    return len(seen)


if __name__ == '__main__':
    for m, n, s in [(3, 3, 2), (3, 3, 3), (4, 4, 2)]:
        print((m, n, s), compare(orbit_representatives(m, n, s)), flush=True)
    rng = Random(23342)
    for m, n, s in [(6, 6, 2), (6, 6, 3), (10, 10, 2)]:
        matrices = (tuple(tuple(rng.randrange(s) for _ in range(n))
                          for _ in range(m)) for _ in range(1000))
        count, stats, examples = compare(matrices)
        print((m, n, s), count, stats, flush=True)
        print('mode counterexample', examples.get('mode'), flush=True)
    for dims in [(3, 3, 2), (3, 3, 3), (4, 4, 2)]:
        print('verified', dims, verify(*dims), flush=True)
