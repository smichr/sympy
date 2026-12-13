"""Sample propositional bool_map workloads, separating ANF and matching costs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations, permutations
from random import Random
from statistics import median
from time import perf_counter

from sympy import And, Or, Xor, Not, ITE, Implies, Equivalent, symbols, ordered
from sympy.logic.boolalg import SOPform, POSform, truth_table, anf_coeffs, is_cnf, is_dnf, _finger
from boomat import match, verify, SearchLimit


def anf_data(expr):
    vs = list(ordered(expr.free_symbols))
    coeffs = anf_coeffs([int(bool(v)) for v in truth_table(expr, vs, input=False)])
    terms = {frozenset(v for j, v in enumerate(vs) if i & (1 << (len(vs)-1-j)))
             for i, c in enumerate(coeffs) if c}
    essential = list(ordered(set().union(*terms)))
    constant = frozenset() in terms
    terms.discard(frozenset())
    matrix = tuple(sorted(tuple(int(v in t) for v in essential) for t in terms))
    return constant, essential, terms, matrix


def read_once(a, b):
    if a.func != b.func or len(a.args) != len(b.args):
        return False
    if a.is_Symbol:
        return b.is_Symbol
    if not all(is_cnf(f) or is_dnf(f) for f in (a, b)):
        return False
    x, y = _finger(a), _finger(b)
    if x.keys() != y.keys() or any(len(x[k]) != len(y[k]) for k in x):
        return False
    mapping = {v: w for k in x for v, w in zip(x[k], y[k])}
    return a.xreplace(mapping) == b and a.count(lambda e: e.is_Symbol) == len(a.free_symbols)


def renamed(a, rng):
    vs = list(ordered(a.free_symbols))
    ws = list(symbols('u:'+str(len(vs))))
    rng.shuffle(ws)
    return a.xreplace(dict(zip(vs, ws)))


def random_expr(vs, rng, depth):
    if depth == 0 or rng.random() < .2:
        x = rng.choice(vs)
        return Not(x) if rng.randrange(4) == 0 else x
    op = rng.choice((And, Or, Xor, Implies, Equivalent, ITE))
    return op(*(random_expr(vs, rng, depth-1) for _ in range(3 if op == ITE else 2)))


def oracle(a, b):
    ca, va, ta, _ = a
    cb, vb, tb, _ = b
    if ca != cb or len(va) != len(vb) or len(ta) != len(tb):
        return False
    return any({frozenset(m[v] for v in t) for t in ta} == tb
               for p in permutations(vb) for m in [dict(zip(va, p))])


def cases(rng, trials):
    a,b,c,d,e,f,x,y,z,w = symbols('a b c d e f x y z w')
    mt = [[0,0,0,1],[0,1,1,1],[1,0,1,1],[1,1,1,1]]
    yield 'regression','sop-pos',SOPform([w,x,y,z],mt),POSform([w,x,y,z],mt),True
    yield 'regression','factored',(a|b)&(a|c),x|(y&z),True
    yield 'regression','inessential',(a&b)|(a&~b),x,True
    yield 'regression','ite',~ITE(b,a,d),~ITE(b,d,c),True
    yield 'regression','constant-true',a|~a,b|~b,True
    yield 'regression','constant-false',a&~a,b&~b,True
    yield 'regression','constants-differ',a|~a,b&~b,False
    yield 'regression','and-or',a&b,x|y,False
    yield 'regression','complement-xor',a^b^c,~(x^y^z),False
    yield 'regression','triangles-hexagon',(a|b)&(b|c)&(c|a)&(d|e)&(e|f)&(f|d),(a|b)&(b|c)&(c|d)&(d|e)&(e|f)&(f|a),False
    for n in (4,6,8):
        vs = list(symbols('v:'+str(n)))
        for expr in (And(*vs),Or(*vs),Xor(*vs),And(*(Or(*vs[i:i+2]) for i in range(0,n,2)))):
            yield 'symmetric',str(expr),expr,renamed(expr,rng),True
        for j in range(trials):
            expr = random_expr(vs,rng,4)
            yield 'random-tree',f'{n}-{j}-rename',expr,renamed(expr,rng),True
            yield 'random-tree',f'{n}-{j}-complement',expr,Not(renamed(expr,rng)),False
            yield 'random-tree',f'{n}-{j}-independent',expr,random_expr(vs,rng,4),None
            pairs = list(combinations(vs,2))
            expr = Xor(*(And(*t) for t in rng.sample(pairs,n)))
            yield 'quadratic-anf',f'{n}-{j}-rename',expr,renamed(expr,rng),True
            yield 'quadratic-anf',f'{n}-{j}-independent',expr,Xor(*(And(*t) for t in rng.sample(pairs,n))),None
    for n in (6,8,10):
        vs = list(symbols('v:'+str(n)))
        a = Xor(*(And(vs[i],vs[(i+1)%n]) for i in range(n)))
        k = n//2
        b = Xor(*(And(vs[i],vs[(i//k)*k+(i+1)%k]) for i in range(n)))
        yield 'cycle-anf',f'{n}-positive',a,renamed(a,rng),True
        yield 'cycle-anf',f'{n}-negative',a,renamed(b,rng),False


def main(seed=0, trials=8, limit=10000, verbose=False):
    buckets = defaultdict(list)
    families = defaultdict(Counter)
    fast = positive = negative = cutoff = 0
    for family,name,a,b,expected in cases(Random(seed),trials):
        eligible = read_once(a,b)
        fast += eligible
        t = perf_counter()
        da,db = anf_data(a),anf_data(b)
        conversion = (perf_counter()-t)*1000
        if expected is None:
            expected = oracle(da,db)
        positive += expected
        negative += not expected
        ca,va,ta,ma = da
        cb,vb,tb,mb = db
        stats = dict(depth=Counter(),attempts=0)
        t = perf_counter()
        if ca != cb or len(va) != len(vb) or len(ta) != len(tb):
            result = False
            bucket = 'constant/shape reject'
        elif not va:
            result = True
            bucket = 'constant match'
        else:
            try:
                witness = match(ma,mb,incremental=True,stats=stats,limit=limit)
            except SearchLimit:
                bucket = 'cutoff'
                result = None
                cutoff += 1
            else:
                result = witness is not None
                g = stats['attempts']
                bucket = ('histogram reject' if not stats['depth'] else
                          'refinement only' if not g else '1-5 guesses' if g <= 5 else
                          '6-100 guesses' if g <= 100 else '>100 guesses')
        elapsed = (perf_counter()-t)*1000
        if result is not None:
            assert result == expected, (name,a,b)
            if result and va:
                verify(ma,mb,witness)
                mapping = dict(zip(va,(vb[i] for i in witness[1])))
                assert {frozenset(mapping[v] for v in term) for term in ta} == tb
        buckets[bucket].append((conversion,elapsed,stats['attempts'],eligible))
        families[family][bucket] += 1
        if verbose:
            print(family,name,expected,len(va),len(ta),len(vb),len(tb),bucket,stats['attempts'],round(conversion,3),round(elapsed,3),flush=True)
    print('positive',positive,'negative',negative,'cutoff',cutoff,'B5 read-once eligible',fast)
    print('outcome count fast_eligible anf_total_ms match_total_ms match_median_ms max_guesses')
    for k,v in buckets.items():
        print(k,len(v),sum(t[3] for t in v),round(sum(t[0] for t in v),3),round(sum(t[1] for t in v),3),round(median(t[1] for t in v),3),max(t[2] for t in v))
    for k,v in families.items():
        print(k,dict(v))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--trials',type=int,default=8)
    p.add_argument('--limit',type=int,default=10000)
    p.add_argument('--verbose',action='store_true')
    args = p.parse_args()
    main(args.seed,args.trials,args.limit,args.verbose)
