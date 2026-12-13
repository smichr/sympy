"""Inventory chromatic supports and pairwise relations; no search."""
from collections import Counter, defaultdict
from math import comb
from random import Random
from time import perf_counter


def inventory(vectors):
    groups = defaultdict(list)
    for vector in vectors:
        key = tuple(sorted(Counter(v for v in vector if v != 0).items()))
        support = sum(1 << i for i, v in enumerate(vector) if v != 0)
        groups[key].append(support)
    result = {}
    for key, supports in groups.items():
        counts = Counter()
        for bits in supports:
            while bits:
                bit = bits & -bits
                bits ^= bit
                counts[bit] += 1
        # Count pairs with overlapping supports, not overlap multiplicity.
        overlaps = sum(bool(u & v) for i, u in enumerate(supports)
                       for v in supports[:i])
        result[key] = (len(supports), len(counts), overlaps,
                       comb(len(supports), 2), max(counts.values(), default=0))
    return result


def pair_profiles(vectors):
    """Multiset of per-vector multisets of joint color histograms."""
    masks = []
    for vector in vectors:
        d = defaultdict(int)
        for i, value in enumerate(vector):
            d[value] |= 1 << i
        masks.append(d)
    keys = [frozenset((v, b.bit_count()) for v, b in d.items()) for d in masks]
    profiles = [Counter() for d in masks]
    for i, a in enumerate(masks):
        for j in range(i):
            b = masks[j]
            joint = frozenset((v, w, n) for v, u in a.items()
                              for w, t in b.items() if (n := (u & t).bit_count()))
            profiles[i][keys[j], joint] += 1
            profiles[j][keys[i], frozenset((w, v, n) for v, w, n in joint)] += 1
    return Counter((key, frozenset(profile.items()))
                   for key, profile in zip(keys, profiles))


def inspect(a):
    axes = a, tuple(zip(*a))
    return tuple((inventory(v), pair_profiles(v)) for v in axes)


def main(seed=0):
    from boomat_hard import cases, permute

    rng = Random(seed)
    for name, a, b, expected in cases(seed):
        start = perf_counter()
        x = inspect(a)
        y = inspect(permute(b, rng))
        different = tuple(i != j for i, j in zip(x, y))
        assert not (expected and any(different)), name
        print(name, 'reject' if any(different) else 'undecided',
              'row/col profiles', *(len(p) for _, p in x),
              'different axes', different,
              'ms', round((perf_counter()-start)*1000, 3), flush=True)
        if expected:
            for axis, (inv, _) in zip(('planks', 'pillars'), x):
                print(' ', axis, inv, flush=True)
    for _ in range(1000):
        m, n = rng.randint(1, 8), rng.randint(1, 8)
        a = tuple(tuple(rng.randrange(4) for _ in range(n)) for _ in range(m))
        assert inspect(a) == inspect(permute(a, rng))
    print('1000 random permutation checks passed')


if __name__ == '__main__':
    main()
