"""Experimental exact-node currency index; not a general subs implementation.

Compare against xreplace, then expose differences from ordered subs.
Keys must be ordinary SymPy Basic nodes with type-sensitive equality.
No scope, extractive matching, or function-head semantics in this control.
"""
from collections import defaultdict
from statistics import median
from timeit import repeat
import sympy as s


def indexed_replace(root, rules):
    buckets = defaultdict(dict)
    for old, new in rules.items():
        buckets[type(old)][old] = new
    memo = {}
    missing = object()
    def visit(node):
        k = id(node)
        result = memo.get(k, missing)
        if result is not missing:
            return result
        bucket = buckets.get(type(node))
        result = bucket.get(node, missing) if bucket else missing
        if result is missing:
            result = node
            args = None
            for i, a in enumerate(node.args):
                b = visit(a)
                if b is not a:
                    if args is None:
                        args = list(node.args)
                    args[i] = b
            if args is not None:
                result = node.func(*args)
        memo[k] = result
        return result
    return visit(root)


def cases():
    x,y,z = s.symbols('x y z')
    for n in (100,800):
        xs = s.symbols(f'a:{n}')
        e = s.Add(*(i*a for i,a in enumerate(xs,1)))
        yield f'flat{n}/miss',e,{x:s.S.One}
        yield f'flat{n}/all',e,dict.fromkeys(xs,s.Integer(2))
        e = s.Tuple(*(s.sin(a)+a**2 for a in xs))
        yield f'mixed{n}',e,{**dict.fromkeys(xs[::2],s.Integer(2)),**{s.sin(a):z for a in xs[1::2]}}
    e=x
    for _ in range(13): e=s.Tuple(e,e)
    yield 'shared/hit',e,{x:s.S.One}
    yield 'shared/miss',e,{y:s.S.One}
    yield 'power extraction',x**4,{x**2:z}
    yield 'product extraction',x*y*z,{x*y:s.S.One}
    yield 'ordered collapse',x**y,{x:s.S.One,y:s.oo}
    yield 'introduced target',x+y,{x:y,y:z}
    yield 'binding',s.Lambda(x,x+y),{x:z}


def ms(fn):
    fn()
    return median(repeat(fn,number=5,repeat=5))*200

if __name__=='__main__':
    print('SymPy',s.__version__)
    print('case xreplace_ms indexed_ms ordered_agrees')
    for name,e,r in cases():
        expected=e.xreplace(r)
        got=indexed_replace(e,r)
        assert got==expected,(name,got,expected)
        ordered=e.subs(list(r.items())) if len(r)<=100 else None
        print(name, f'{ms(lambda:e.xreplace(r)):.4f}',f'{ms(lambda:indexed_replace(e,r)):.4f}',got==ordered if ordered is not None else 'skipped')
