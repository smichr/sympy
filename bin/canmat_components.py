"""Experimental component canonicalization for bin/canmat.py.

Leaf peeling is inspired by CartesianProduct.singletons in smichr's C13n
(https://gist.github.com/smichr/37aa220c506713ae384c06306774beda).
Tree and unicyclic components are ordered without arbitrary permutations.
"""
from itertools import product

from canmat import (
    transpose, colors, krylov, refine, loop4, ordered_if_resolved, reference,
)


def components(a):
    """Return bipartite connected components, including isolated vertices."""
    m, n = len(a), len(a[0])
    adj = [{} for _ in range(m+n)]
    for i, row in enumerate(a):
        for j, x in enumerate(row, m):
            if x:
                adj[i][j] = adj[j][i] = x
    unseen = set(range(m+n))
    while unseen:
        todo = [unseen.pop()]
        nodes = []
        while todo:
            i = todo.pop()
            nodes.append(i)
            new = unseen.intersection(adj[i])
            unseen.difference_update(new)
            todo.extend(new)
        yield nodes, adj


def rooted_order(i, parent, adj, blocked):
    """Return the nested weighted-tree signature and its vertex order."""
    children = []
    for j, w in adj[i].items():
        if j != parent and j not in blocked:
            key, order = rooted_order(j, i, adj, blocked)
            children.append(((w, key), order))
    children.sort(key=lambda x: x[0])
    return (tuple(key for key, _ in children),
            [i] + [j for _, order in children for j in order])


def peel_core(nodes, adj, limit=0):
    """Peel leaves in rounds; limit=2 preserves a tree's center."""
    active = set(nodes)
    degrees = {i: len(adj[i]) for i in nodes}
    while len(active) > limit:
        leaves = {i for i in active if degrees[i] <= 1}
        if not leaves:
            break
        active -= leaves
        for i in leaves:
            for j in adj[i]:
                if j in active:
                    degrees[j] -= 1
    return active


def tree_order(nodes, adj, m):
    """Canonical bipartite tree order by rooting at its center."""
    center = peel_core(nodes, adj, 2)
    root = min(center)  # if two centers, the row vertex precedes the column
    _, order = rooted_order(root, None, adj, set())
    return [i for i in order if i < m], [i-m for i in order if i >= m]


def cycle_order(nodes, adj, m):
    """Order a unicyclic component by its decorated core cycle."""
    core = peel_core(nodes, adj)
    trees = {i: rooted_order(i, None, adj, core) for i in core}
    candidates = []
    for root in core:
        if root >= m:
            continue
        for nxt in core.intersection(adj[root]):
            path = [root]
            while nxt != root:
                prev = path[-1]
                path.append(nxt)
                nxt, = core.intersection(adj[nxt]) - {prev}
            key = tuple((trees[i][0], adj[i][j])
                        for i, j in zip(path, path[1:] + path[:1]))
            order = [v for i in path for v in trees[i][1]]
            candidates.append((key, order))
    _, order = min(candidates, key=lambda x: x[0])
    return [i for i in order if i < m], [i-m for i in order if i >= m]


def component_form(a, cycles=True):
    """Separate components, canonically order trees, fingerprint other blocks."""
    m, n = len(a), len(a[0])
    blocks = []
    for nodes, adj in components(a):
        edges = sum(len(adj[i]) for i in nodes)//2
        if edges == len(nodes)-1:
            r, c = tree_order(nodes, adj, m)
            b = tuple(tuple(a[i][j] for j in c) for i in r)
        elif cycles and edges == len(nodes):
            r, c = cycle_order(nodes, adj, m)
            b = tuple(tuple(a[i][j] for j in c) for i in r)
        else:
            r = [i for i in nodes if i < m]
            c = [i-m for i in nodes if i >= m]
            b = tuple(tuple(a[i][j] for j in c) for i in r)
            t = transpose(b)
            rr, cc = colors(krylov(t)), colors(krylov(b))
            rr, cc = refine(b, rr, cc)
            rr, cc = colors(zip(rr, loop4(b))), colors(zip(cc, loop4(t)))
            rr, cc = refine(b, rr, cc)
            b = ordered_if_resolved(b, rr, cc)
            if b is None:
                return None
        blocks.append((len(r), len(c), b))
    out = [[0]*n for _ in range(m)]
    i = j = 0
    for nr, nc, b in sorted(blocks):
        for k, row in enumerate(b):
            out[i+k][j:j+nc] = row
        i += nr
        j += nc
    return tuple(map(tuple, out))


def experiment(m, n, s):
    seen = {}
    for flat in product(range(s), repeat=m*n):
        a = tuple(flat[i:i+n] for i in range(0, m*n, n))
        target = reference(a)
        results = (component_form(a, False), component_form(a))
        assert all(r is None or reference(r) == target for r in results)
        assert seen.setdefault(target, results) == results
    return len(seen), tuple(sum(x[i] is not None for x in seen.values())
                            for i in range(2))


if __name__ == '__main__':
    for m, n, s in [(3, 3, 2), (3, 3, 3), (4, 4, 2)]:
        print((m, n, s), experiment(m, n, s), flush=True)
