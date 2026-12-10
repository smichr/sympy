"""Canonicalize weighted bipartite graphs by their suppressed 2-cores.

Experimental, exact ordered numeric entries, nonempty rectangular matrices.
Zero denotes absence of an edge. A junction budget limits the search; None
means unresolved, not inequivalent. See SymPy issue #23342.
"""
from collections import defaultdict
from itertools import permutations, product
from math import factorial, prod

from canmat_components import (
    components, rooted_order, peel_core, tree_order, cycle_order, reference,
)


def refine_cells(cells, decorated):
    """Split junction cells by the multiset of decorated neighbor colors."""
    incident = defaultdict(list)
    for path, f, r in decorated:
        i, j = path[0], path[-1]
        incident[i].append((f, j))
        incident[j].append((r, i))
    while True:
        color = {i: k for k, cell in enumerate(cells) for i in cell}
        groups = defaultdict(list)
        for cell in cells:
            for i in cell:
                key = (color[i], tuple(sorted(
                    (f, color[j]) for f, j in incident[i])))
                groups[key].append(i)
        refined = [groups[k] for k in sorted(groups)]
        if len(refined) == len(cells):
            return cells
        cells = refined


def kernel_data(nodes, adj, m, refine=True):
    """Return decorated paths, rooted trees and invariant junction cells."""
    core = peel_core(nodes, adj)
    nbr = {i: core.intersection(adj[i]) for i in core}
    junctions = {i for i in core if len(nbr[i]) > 2}
    trees = {i: rooted_order(i, None, adj, core) for i in core}
    paths = []
    used = set()
    for i in junctions:
        for j in nbr[i]:
            if (i, j) in used:
                continue
            path = [i, j]
            while path[-1] not in junctions:
                k, = nbr[path[-1]] - {path[-2]}
                path.append(k)
            for u, v in zip(path, path[1:]):
                used.update(((u, v), (v, u)))
            paths.append(tuple(path))

    def signature(path):
        return (tuple(adj[u][v] for u, v in zip(path, path[1:])),
                tuple(trees[i][0] for i in path[1:-1]))

    groups = defaultdict(list)
    incident = defaultdict(list)
    decorated = []
    for path in paths:
        f, r = signature(path), signature(path[::-1])
        i, j = path[0], path[-1]
        incident[i].append(f)
        incident[j].append(r)
        decorated.append((path, f, r))
    for i in junctions:
        key = (i >= m, trees[i][0], tuple(sorted(incident[i])))
        groups[key].append(i)
    cells = [groups[k] for k in sorted(groups)]
    if refine:
        cells = refine_cells(cells, decorated)
    return trees, decorated, cells


def kernel_order(nodes, adj, m, budget, refine=True):
    """Order a connected component with at least two independent cycles."""
    trees, decorated, cells = kernel_data(nodes, adj, m, refine)
    if budget is not None and prod(factorial(len(c)) for c in cells) > budget:
        return None

    best = None
    for blocks in product(*(permutations(c) for c in cells)):
        order = [i for block in blocks for i in block]
        index = {i: j for j, i in enumerate(order)}
        edges = []
        for path, f, r in decorated:
            i, j = index[path[0]], index[path[-1]]
            if (i, j, f) > (j, i, r):
                i, j, f, path = j, i, r, path[::-1]
            edges.append(((i, j, f), path))
        edges.sort(key=lambda x: x[0])
        key = tuple(k for k, _ in edges)
        if best is None or key < best:
            best = key
            vertex_order = order + [i for _, p in edges for i in p[1:-1]]
    order = [v for i in vertex_order for v in trees[i][1]]
    return [i for i in order if i < m], [i-m for i in order if i >= m]


def kernel_form(a, budget=10000, refine=True):
    """Canonical representative, or None if a component exceeds budget."""
    m, n = len(a), len(a[0])
    blocks = []
    for nodes, adj in components(a):
        beta = sum(len(adj[i]) for i in nodes)//2 - len(nodes) + 1
        if beta == 0:
            r, c = tree_order(nodes, adj, m)
        elif beta == 1:
            r, c = cycle_order(nodes, adj, m)
        else:
            result = kernel_order(nodes, adj, m, budget, refine)
            if result is None:
                return None
            r, c = result
        b = tuple(tuple(a[i][j] for j in c) for i in r)
        blocks.append((len(r), len(c), b))
    out = [[0]*n for _ in range(m)]
    i = j = 0
    for nr, nc, b in sorted(blocks):
        for k, row in enumerate(b):
            out[i+k][j:j+nc] = row
        i += nr
        j += nc
    return tuple(map(tuple, out))


def experiment(m, n, s, budget=10000):
    """Check equivalence and identical output over every labeled matrix."""
    seen = {}
    for flat in product(range(s), repeat=m*n):
        a = tuple(flat[i:i+n] for i in range(0, m*n, n))
        target = reference(a)
        result = kernel_form(a, budget)
        assert result is None or reference(result) == target
        assert seen.setdefault(target, result) == result
    return len(seen), sum(x is not None for x in seen.values())


if __name__ == '__main__':
    for m, n, s in [(3, 3, 2), (3, 3, 3), (4, 4, 2)]:
        print((m, n, s), experiment(m, n, s), flush=True)
