"""Compare memo policies for exact-node replacement, not general subs.
Run: python morph/mcx_selective.py
"""
from collections import defaultdict
from statistics import median
from timeit import repeat
import sympy as s
from mcx_batch import cases, indexed_replace


def selective(root, rules, policy='nonleaf'):
    buckets = defaultdict(dict)
    for old, new in rules.items():
        buckets[type(old)][old] = new
    memo = {}
    missing = object()
    def visit(node):
        args = node.args
        track = policy == 'nonleaf' and bool(args) or policy == 'branch' and len(args) > 1
        if track:
            key = id(node)
            result = memo.get(key, missing)
            if result is not missing:
                return result
        bucket = buckets.get(type(node))
        result = bucket.get(node, missing) if bucket else missing
        if result is missing:
            result = node
            changed = None
            for i, a in enumerate(args):
                b = visit(a)
                if b is not a:
                    if changed is None:
                        changed = list(args)
                    changed[i] = b
            if changed is not None:
                result = node.func(*changed)
        if track:
            memo[key] = result
        return result
    return visit(root)


def extra_cases():
    x,y = s.symbols('x y')
    u = x
    for _ in range(60):
        u = s.sin(u, evaluate=False)
    yield 'unary60', u, {x:y}
    yield 'shared_unary60', s.Tuple(*([u]*200)), {x:y}
    yield 'small', x+y, {x:s.S.One}


def ms(f):
    f()
    return median(repeat(f, number=10, repeat=5))*100

if __name__ == '__main__':
    print('SymPy', s.__version__)
    print('case xreplace all nonleaf branch none (ms)')
    for name,e,r in (*cases(), *extra_cases()):
        expected = e.xreplace(r)
        fs = [lambda:e.xreplace(r),lambda:indexed_replace(e,r)]
        fs += [lambda p=p:selective(e,r,p) for p in ('nonleaf','branch','none')]
        assert all(f()==expected for f in fs), name
        print(name, *(f'{ms(f):.4f}' for f in fs), flush=True)
