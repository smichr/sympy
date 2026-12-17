"""Native exact-linear Add experiment; not production subs.
Ordered pairs only, rational coefficients and ordinary commutative Symbols.
Compound extraction follows installed SymPy 1.14 Add._eval_subs, not asubs.
"""
from random import Random
from statistics import median
from timeit import repeat
import sympy as s
from sympy.core.basic import _aresame
from sympy.core.cache import clear_cache


def linear(e):
    """Return coefficient dict, or None outside the audited representation."""
    if e.is_Rational:
        return {s.S.One: e} if e else {}
    if type(e) is s.Symbol and e.is_commutative is True:
        return {e: s.S.One}
    d = {}
    for a in s.Add.make_args(e):
        c, t = a.as_coeff_Mul(rational=True)
        if not c.is_Rational or not (t is s.S.One or
                type(t) is s.Symbol and t.is_commutative is True):
            return None
        if t in d or not _aresame(c*t, a):
            return None
        if c:
            d[t] = c
    if not _aresame(s.Add(*(c*t for t,c in d.items())), e):
        return None
    return d


def native_add(expr, rules, stats=None):
    rules = [(s.sympify(a), s.sympify(b)) for a,b in rules]
    d = linear(expr)
    if d is None:
        return expr.subs(rules)
    one = s.S.One
    def rebuild():
        return s.Add(*(c*t for t,c in d.items()))
    def update(t, c):
        c += d.get(t, s.S.Zero)
        if c:
            d[t] = c
        else:
            d.pop(t, None)
    events = 0
    for i,(old,new) in enumerate(rules):
        if _aresame(old,new):
            continue
        if type(old) is s.Symbol and old.is_commutative is True:
            if old not in d:
                continue
            nd = linear(new)
            if nd is not None:
                c = d.pop(old)
                for t,v in nd.items():
                    update(t,c*v)
                events += 1
                continue
        elif type(old) is s.Add:
            od, nd = linear(old), linear(new)
            if od is not None and nd is not None and len(d) >= 2:
                terms = [(t,c) for t,c in od.items() if t is not one]
                for sign in (1,-1):
                    if all(d.get(t) == sign*c for t,c in terms):
                        for t,c in terms:
                            del d[t]
                        update(one,-sign*od.get(one,s.S.Zero))
                        for t,c in nd.items():
                            update(t,sign*c)
                        events += 1
                        break
                continue
        if stats is not None:
            stats.update(events=events, barrier=i)
        return rebuild().subs(rules[i:])
    if stats is not None:
        stats.update(events=events, barrier=None)
    return rebuild()


def cases():
    x,y,z,w = s.symbols('x y z w')
    yield 'emergence', x+y+w, [(x,2),(y+2,z)]
    yield 'introduced', x+y, [(x,y),(y,z)]
    yield 'cancellation', x+y, [(x,-y),(y,2)]
    yield 'self-reference', x+y, [(x,x+1),(x,2)]
    yield 'signed extraction', x+y+w, [(-x-y,z)]
    yield 'constant adjustment', x+y+3, [(x+2,z)]
    yield 'collapse barrier', x+y, [(x,-y),(z+1,w)]
    yield 'numeric barrier', x+y, [(x,2),(2,3)]
    yield 'power barrier', x+y, [(x,x**2),(x**2,z)]
    yield 'held barrier', s.Add(x,x,evaluate=False), [(x,2)]
    yield 'infinity barrier', x+y, [(x,s.oo),(y,-s.oo)]
    yield 'scaled nonmatch', 2*x+2*y+w, [(x+y,z)]
    for n in (100,800):
        xs = s.symbols(f'a:{n}')
        e = s.Add(*(i*v for i,v in enumerate(xs,1)))
        yield f'flat{n}/dense', e, [(v,2) for v in xs]
        yield f'flat{n}/sparse', e, [(x,2),(xs[0],3)]


def fuzz(n=2000):
    rng=Random(42)
    xs=s.symbols('x:4')
    def expr():
        return s.Add(*(rng.randrange(-2,3)*v for v in xs),rng.randrange(-2,3))
    for i in range(n):
        e=expr()
        r=[(rng.choice(xs) if rng.randrange(2) else expr(),expr()) for _ in range(5)]
        a,b=native_add(e,r),e.subs(r)
        assert _aresame(a,b),(i,e,r,a,b)


def ms(fn, number=3):
    fn()
    return median(repeat(fn, number=number, repeat=3))*1000/number


if __name__=='__main__':
    print('SymPy', s.__version__,flush=True)
    fuzz()
    print('2000 seeded differential tests passed',flush=True)
    for name,e,r in cases():
        stats={}; a=native_add(e,r,stats); b=e.subs(r)
        assert _aresame(a,b),(name,a,b)
        if name.startswith('flat800'):
            from time import perf_counter
            clear_cache(); t=perf_counter(); e.subs(r); baseline=(perf_counter()-t)*1000
        else:
            baseline=ms(lambda:e.subs(r))
        print(name,stats,'subs',round(baseline,3),'native',round(ms(lambda:native_add(e,r)),3),flush=True)
