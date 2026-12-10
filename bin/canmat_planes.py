"""Projective-plane incidence matrices and bounded symmetry searches."""
from collections import Counter
from itertools import product
from math import factorial
from random import Random
from time import perf_counter

from sympy.combinatorics import Permutation, PermutationGroup

from canmat_kernel import components, kernel_data, refine_cells


def projective_plane(q):
    """PG(2,q), for prime q in (2,3,5,7), or q=4."""
    if q not in (2, 3, 4, 5, 7):
        raise ValueError('unsupported field')
    vectors = [(1, a, b) for a, b in product(range(q), repeat=2)]
    vectors += [(0, 1, a) for a in range(q)] + [(0, 0, 1)]

    def mul4(a, b):
        p = (a if b & 1 else 0) ^ (a << 1 if b & 2 else 0)
        return p ^ 7 if p & 4 else p

    def incident(a, b):
        if q == 4:
            x, y, z = (mul4(i, j) for i, j in zip(a, b))
            return int(x ^ y ^ z == 0)
        return int(sum(i*j for i, j in zip(a, b)) % q == 0)

    a = tuple(tuple(incident(u, v) for v in vectors) for u in vectors)
    assert all(sum(row) == q+1 for row in a)
    assert all(sum(x*y for x, y in zip(row, other)) == 1
               for i, row in enumerate(a) for other in a[:i])
    assert a == tuple(zip(*a))
    return a


def plane_search(a, budget=10000, prune=False):
    """Search a connected square binary graph of minimum degree three.

    Return form (None if incomplete), counters, and generator count.
    prune may be False, True (simple pruning), or 'group'.
    """
    m = len(a)
    if not m or any(len(row) != m or any(x not in (0, 1) for x in row)
                    for row in a):
        raise ValueError('expected a nonempty square binary matrix')
    parts = list(components(a))
    if len(parts) != 1 or min(map(len, parts[0][1])) < 3:
        raise ValueError('expected a connected graph of minimum degree three')
    (nodes, adj), = parts
    _, decorated, cells = kernel_data(nodes, adj, m)
    best = best_order = None
    generators = []
    group = PermutationGroup(Permutation(2*m-1)) if prune == 'group' else None
    stabilizers = {}
    counts = Counter()

    def orbit(v, fixed):
        if prune == 'group':
            if fixed not in stabilizers:
                subgroup = group
                for i in fixed:
                    subgroup = subgroup.stabilizer(i)
                stabilizers[fixed] = subgroup
            return stabilizers[fixed].orbit(v)
        gens = [g for g in generators if all(g[i] == i for i in fixed)]
        reached = {v}
        todo = [v]
        while todo:
            i = todo.pop()
            for g in gens:
                j = g[i]
                if j not in reached:
                    reached.add(j)
                    todo.append(j)
        return reached

    def visit(cells, fixed):
        nonlocal best, best_order, group
        if counts['nodes'] >= budget:
            return False
        counts['nodes'] += 1
        tied = [(len(c), k) for k, c in enumerate(cells) if len(c) > 1]
        if not tied:
            counts['leaves'] += 1
            order = tuple(c[0] for c in cells)
            rows = [i for i in order if i < m]
            cols = [j-m for j in order if j >= m]
            b = tuple(tuple(a[i][j] for j in cols) for i in rows)
            if best is None or b < best:
                best, best_order = b, order
            elif prune and b == best:
                g = dict(zip(best_order, order))
                assert all(a[i][j] == a[g[i]][g[j+m]-m]
                           for i in range(m) for j in range(m))
                if prune == 'group':
                    perm = Permutation([g[i] for i in range(2*m)])
                    if not group.contains(perm):
                        generators.append(perm)
                        group = PermutationGroup(generators)
                        stabilizers.clear()
                elif g not in generators and any(g[i] != i for i in g):
                    generators.append(g)
            return True
        _, k = min(tied)
        done = set()
        for i in cells[k]:
            if prune and orbit(i, fixed) & done:
                counts['pruned'] += 1
                continue
            child = cells[:k] + [[i], [j for j in cells[k] if j != i]] + cells[k+1:]
            if not visit(refine_cells(child, decorated), fixed + (i,)):
                return False
            done.add(i)
        return True

    complete = visit(cells, ())
    return best if complete else None, dict(counts), len(generators)


def experiment():
    rng = Random(23342)
    for q in (2, 3, 4, 5):
        a = projective_plane(q)
        n = len(a)
        (nodes, adj), = components(a)
        _, decorated, cells = kernel_data(nodes, adj, n)
        child = [[cells[0][0]], cells[0][1:]] + cells[1:]
        print('q:', q, 'size:', n, 'peak:', factorial(n)**2,
              'after one mark:', [len(c) for c in refine_cells(child, decorated)],
              flush=True)
        start = perf_counter()
        plain, counts, _ = plane_search(a, 10000 if q <= 3 else 1000)
        print('plain', counts, 'complete:', plain is not None,
              'seconds:', round(perf_counter()-start, 3), flush=True)
        start = perf_counter()
        form, counts, gens = plane_search(a, prune=True)
        print('pruned', counts, 'complete:', form is not None, 'generators:', gens,
              'seconds:', round(perf_counter()-start, 3), flush=True)
        start = perf_counter()
        grouped, gc, ng = plane_search(a, prune='group')
        print('group', gc, 'complete:', grouped is not None, 'generators:', ng,
              'seconds:', round(perf_counter()-start, 3), flush=True)
        if grouped is not None:
            assert form is None or form == grouped
            assert plain is None or plain == grouped
            form = grouped
        if form is not None:
            assert plain is None or plain == form
            for _ in range(3):
                r, c = [rng.sample(range(n), n) for _ in range(2)]
                b = tuple(tuple(a[i][j] for j in c) for i in r)
                assert plane_search(b, prune='group')[0] == form
            print('permutation checks passed', flush=True)


if __name__ == '__main__':
    experiment()
