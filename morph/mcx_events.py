"""Sparse ordered-rule scheduling experiment, not a production subs engine.

Only audited scalar arithmetic types are eligible for skipping absent symbol
rules. Other targets and receivers are barriers. Existing subs executes events.
"""
from bisect import bisect_left
from collections import defaultdict
from timeit import repeat
from statistics import median
import sympy as s
from sympy.core.basic import _aresame

_ALLOWED = (s.Symbol, s.Integer, s.Rational, s.Add, s.Mul, s.Pow,
            type(s.S.Zero), type(s.S.One), type(s.S.NegativeOne), type(s.S.Half))

def scheduled(expr, rules, stats=None):
    rules = tuple((s.sympify(a), s.sympify(b)) for a,b in rules)
    index = defaultdict(list)
    barriers = []
    for i,(a,b) in enumerate(rules):
        if type(a) is s.Symbol and a.is_commutative:
            index[a].append(i)
        else:
            barriers.append(i)
    memo = {}
    def support(e):
        # Keep strong references: discarded intermediate ids can be reused.
        key = id(e)
        if key in memo:
            return memo[key][1]
        if type(e) not in _ALLOWED or e.is_commutative is not True:
            result = None
        elif type(e) is s.Symbol:
            result = frozenset((e,)) if e in index else frozenset()
        else:
            result = frozenset()
            for a in e.args:
                sub = support(a)
                if sub is None:
                    result = None
                    break
                result = result.union(sub)
        memo[key] = (e,result)
        return result
    def next_at(seq, start):
        j = bisect_left(seq,start)
        return seq[j] if j < len(seq) else len(rules)
    i = 0
    executed = []
    while i < len(rules):
        relevant = support(expr)
        if relevant is not None:
            k = next_at(barriers,i)
            for symbol in relevant:
                k = min(k,next_at(index[symbol],i))
            i = k
        if i == len(rules):
            break
        old,new = rules[i]
        expr = expr.subs(old,new)
        executed.append(i)
        i += 1
    if stats is not None:
        stats.update(events=executed, nodes=len(memo), skipped=len(rules)-len(executed))
    return expr

def cases():
    x,y,z = s.symbols('x y z')
    a = s.symbols('a:1000')
    yield 'collapse', (x-1)*y, [(x,1),(z,3),(y,s.oo)]
    yield 'emergence', x+y, [(x,2),(y+2,z)]
    yield 'introduced', x+y, [(x,y),(y,z)]
    yield 'new currency', x+y, [(x,s.sin(z)),(z,2)]
    yield 'new dependency', x, [(x,y),(y,z),(z,3)]
    yield 'pow order', x**y, [(y,s.oo),(x,1)]
    yield 'extraction', x**4, [(x**2,z)]
    yield 'sparse1000', x+y, [(v,2) for v in a]+[(x,3)]
    e=s.Add(*(i*v for i,v in enumerate(a[:100],1)))
    yield 'flat sparse', e, [(v,2) for v in a[100:200]]+[(a[0],3)]
    yield 'flat dense', e, [(v,2) for v in a[:100]]
    yield 'binding barrier', s.Lambda(x,x+y), [(y,z),(x,z)]

def ms(f):
    f()
    return median(repeat(f,number=3,repeat=5))*1000/3

if __name__=='__main__':
    print('SymPy',s.__version__)
    for name,e,r in cases():
        d={}; got=scheduled(e,r,d); expected=e.subs(r)
        assert _aresame(got,expected), (name,got,expected)
        print(name,len(r),len(d['events']),d['nodes'],round(ms(lambda:e.subs(r)),3),round(ms(lambda:scheduled(e,r)),3),flush=True)
