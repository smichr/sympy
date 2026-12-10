"""Stress-test junction refinement on connected regular binary matrices.

Individualization here is an experimental fallback for graphs with no
suppressed paths or peeled trees. It is not a general kernel canonicalizer.
"""
from collections import Counter
from itertools import permutations
from math import factorial, prod
from random import Random

from canmat_background import background_form, choices, select
from canmat_kernel import components, kernel_data, refine_cells, reference


ASYMMETRIC = tuple(tuple(map(int, row)) for row in (
    '01010100',
    '01001001',
    '10100010',
    '00001110',
    '01110000',
    '10010001',
    '00001011',
    '10100100',
))


def circulant(n, offsets=(0, 1, 3)):
    return tuple(tuple(int((j-i) % n in offsets) for j in range(n))
                 for i in range(n))


def automorphisms(a):
    """Count independent row/column permutations fixing a small matrix."""
    cols = tuple(zip(*a))
    counts = Counter(cols)
    row_count = sum(Counter(tuple(c[i] for i in p) for c in cols) == counts
                    for p in permutations(range(len(a))))
    return row_count*prod(factorial(k) for k in counts.values())


def individualized_orders(cells, decorated):
    """Branch on a smallest non-singleton cell and refine each child."""
    tied = [(len(c), k) for k, c in enumerate(cells) if len(c) > 1]
    if not tied:
        yield tuple(c[0] for c in cells)
        return
    _, k = min(tied)
    for i in cells[k]:
        child = cells[:k] + [[i], [j for j in cells[k] if j != i]] + cells[k+1:]
        yield from individualized_orders(refine_cells(child, decorated), decorated)


def regular_form(a):
    """Canonicalize a connected binary graph of minimum degree at least 3."""
    m = len(a)
    (nodes, adj), = components(a)
    assert min(map(len, adj)) >= 3
    _, decorated, cells = kernel_data(nodes, adj, m)
    best = None
    leaves = 0
    for order in individualized_orders(cells, decorated):
        rows = [i for i in order if i < m]
        cols = [j-m for j in order if j >= m]
        b = tuple(tuple(a[i][j] for j in cols) for i in rows)
        if best is None or b < best:
            best = b
        leaves += 1
    return best, leaves


def experiment():
    rng = Random(23342)
    examples = [('circulant %s' % n, circulant(n))
                for n in (6, 7, 8, 10, 12)]
    examples.append(('asymmetric 8', ASYMMETRIC))
    for name, a in examples:
        scores = choices(a)
        peak = scores[select(scores, 'peak')][4]
        assert background_form(a) is None
        form, leaves = regular_form(a)
        assert regular_form(form) == (form, leaves)
        for _ in range(10):
            r = rng.sample(range(len(a)), len(a))
            c = rng.sample(range(len(a[0])), len(a[0]))
            b = tuple(tuple(a[i][j] for j in c) for i in r)
            assert regular_form(b) == (form, leaves)
        aut = None
        if len(a) <= 8:
            assert reference(a) == reference(form)
            aut = automorphisms(a)
        print(name, 'peak:', peak, 'leaves:', leaves, 'automorphisms:', aut,
              flush=True)
    assert automorphisms(ASYMMETRIC) == 1
    assert reference(circulant(8)) != reference(ASYMMETRIC)


if __name__ == '__main__':
    experiment()
