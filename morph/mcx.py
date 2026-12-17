"""MCX conservative currency census (experimental, not production code).
Run separately: temporarily wraps class hooks and clears caches.
"""
from collections import Counter
from contextlib import contextmanager
from time import perf_counter
import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.function import Application
from sympy.core.cache import clear_cache

def rejects(cls, old):
    # Only audited early-None cases; unknown hooks are retained.
    if cls is Basic:
        return True
    if cls is s.Add:
        return not old.is_Add and old is not s.oo
    if cls is s.Mul:
        return not old.is_Mul
    if cls is s.Symbol:
        return not old.is_Pow
    if cls is Application:
        return not old.is_Function
    return False

@contextmanager
def census(skip=False):
    counts = Counter()
    classes = [Basic, s.Add, s.Mul, s.Symbol, Application, s.Pow,
               s.Number, s.exp, s.Derivative, s.Piecewise]
    originals = {cls: cls.__dict__['_eval_subs'] for cls in classes}
    def wrap(cls, orig):
        def hook(self, old, new):
            eligible = rejects(cls, old)
            counts['calls'] += 1
            counts['rejectable'] += eligible
            if skip and eligible:
                return None
            result = orig(self, old, new)
            counts['non_none'] += result is not None
            counts['changed'] += result is not None and not _aresame(self, result)
            if eligible and result is not None:
                raise AssertionError((cls, self, old, new, result))
            return result
        return hook
    clear_cache()
    try:
        for cls, orig in originals.items():
            cls._eval_subs = wrap(cls, orig)
        yield counts
    finally:
        for cls, orig in originals.items():
            cls._eval_subs = orig
        clear_cache()

def cases():
    x,y,z = s.symbols('x y z')
    xs = s.symbols('a:100')
    yield 'flat100/atomic', s.Add(*(i*a for i,a in enumerate(xs,1))), list(zip(xs,[s.Integer(2)]*100))
    yield 'flat100/miss', s.Add(*(i*a for i,a in enumerate(xs,1))), [(x,2)]
    yield 'power', s.Tuple(x**4,x**6,s.sin(x),y**3,x), [(x**2,z)]
    yield 'product', s.Tuple(x*y*z,x**2*y**2,s.sin(x*y)), [(x*y,z)]
    yield 'sum', s.Tuple(x+y+z,s.sin(x+y),x*y), [(x+y,z)]
    yield 'order', x**y, [(x,1),(y,s.oo)]
    yield 'infinity', x-s.oo, [(s.oo,y)]
    yield 'function', s.sin(x)+s.cos(y), [(s.sin,s.exp),(x,2)]
    yield 'binding', s.Lambda(x,x+y), [(y,x)]

def main():
    print('SymPy',s.__version__)
    print('case calls rejectable changed baseline_ms filtered_ms')
    for name,e,r in cases():
        clear_cache(); expected=e.subs(r)
        rows=[]
        for skip in (False,True):
            with census(skip) as counts:
                t=perf_counter(); result=e.subs(r); elapsed=(perf_counter()-t)*1000
                assert result.dummy_eq(expected), (name,result,expected)
                rows.append((counts.copy(),elapsed))
        c,t=rows[0]; print(name,c['calls'],c['rejectable'],c['changed'],round(t,3),round(rows[1][1],3))
if __name__=='__main__': main()
