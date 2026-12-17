"""Warm-cache census experiment. Run python morph/morph_bench.py."""
from timeit import repeat
from statistics import median
import sympy as s
from morph_census import pull, push, symbol_replace

def cases():
    for n in (100, 800):
        xs = s.symbols(f'x:{n}')
        expr = s.Add(*(i*x for i,x in enumerate(xs, 1)))
        for k in (0, 1, n):
            rules = {x:s.Integer(2) for x in xs[:k]} or {s.Symbol('absent'):s.S.One}
            yield f'flat{n}/{k}', expr, rules
    x,y = s.symbols('x y')
    node = x
    for _ in range(13):
        node = s.Tuple(node,node)
    yield 'shared13/hit', node, {x:s.S.One}
    yield 'shared13/miss', node, {y:s.S.One}
    node = x
    for i in range(100):
        node = s.Tuple(node,s.Integer(i))
    yield 'deep100', node, {x:s.S.One}
    common = s.sin(x+y)
    yield 'forest200', s.Tuple(*(s.Tuple(a,common) for a in s.symbols('a:200'))), {x:s.S.One}

def ms(fn):
    fn()
    return median(repeat(fn,number=5,repeat=5))*200

if __name__ == '__main__':
    print('SymPy',s.__version__)
    print('case nodes edges affected xreplace pull push hybrid sympull symreplace')
    for name,e,r in cases():
        p,_ = pull(e,r)
        seen,affected,parents = push(e,r)
        assert set(p)==seen and {k for k,v in p.items() if v}==affected
        assert pull(e,r,reverse=True)[0]==pull(e,r,symbols=True)[0]==p
        assert symbol_replace(e,r)==e.xreplace(r)
        vals=[ms(f) for f in (lambda:e.xreplace(r),lambda:pull(e,r),lambda:push(e,r),lambda:pull(e,r,reverse=True),lambda:pull(e,r,symbols=True),lambda:symbol_replace(e,r))]
        print(name,len(seen),sum(map(len,parents.values())),len(affected),*(f'{v:.3f}' for v in vals))
