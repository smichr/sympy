"""Independent F34 correctness tests. AI-assisted (GPT-6.2)."""
from collections import Counter
from random import Random
import argparse

import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from sympy.core.parameters import distribute

from morph import Session
from workloads import reported_poly, random_poly, random_cases, wide_cases, dense_cases, anchored_cases


def check(expr, mappings, counts, expect=None):
    session = Session(expr)
    before = s.srepr(expr)
    for mapping, kwargs in mappings:
        clear_cache()
        expected = expr.subs(mapping, **kwargs)
        clear_cache()
        got = session.run(mapping, **kwargs)
        assert _aresame(got, expected), (expr, mapping, kwargs, session.last_path, got, expected)
        if expect:
            assert session.last_path == expect, (expr, mapping, expect, session.last_path)
        counts[session.last_path] += 1
    assert s.srepr(expr) == before
    return session


def audit():
    a,b,c,x,y,z,u,v,w = s.symbols('a b c x y z u v w')
    counts = Counter()
    # Include proven anchored, overlapping child/parent factors, collisions,
    # type transitions, nested full coverage, and unproven partial shapes.
    cases = [
        u*(a*x+y+2)+v*(b*x+z+3)+w,
        u*(a*x+y+2)-u*(x+y+2)+w,
        u*(a*x+y+2)*(b*x+y+2)+v,
        a*(b*x+y+2)+v,
        u*(a*x+y)+v,
        u*(a*x+y)*x+v,
        u*(a*x+y)*(b*z+w)+v,
        (a*x+y)*(b*z+w)+v,
        x*(a*y+z+1)*(b*y+z+1)+u,
        (a*(b*x+y)+v)*(c*(b*x+y)+v)+w,
        x*y*(a*u+v+1)+x*y*(b*u+v+1)+z,
        (a+x+y)*(b+x+y)+z,
        u*(a*z+x+y)-u*(b*z+x+y)+v,
        u*(a+x+y)+u*(b+x+y)+v,
        u*(a+x+y)+v*(b+x-y)+z,
        u*(a*z+x+y)+v*(b*z+x+y)+w,
        x**2*(a*x+y)+u*(b*x+y)+3,
        x*y+x*z+2*x+3,
        x**2*y-x*y+y,
        x, x**2, s.S.Zero, s.S.Half,
    ]
    ds = [{a:i,b:j} for i in (0,1,-1,s.Rational(2,3))
                    for j in (0,1,-1,s.Rational(-1,2))]
    ds += [{a:0,b:0,u:0},{a:0,b:0,x:0},{a:2,b:2,x:1},
           {a:1,b:1,u:-2},{a:0,b:0,y:0},{a:0,b:0,c:0},
           {a:1,b:-2,x:1,y:2,z:0,u:2,v:3,w:4}]
    for expr in cases:
        check(expr,[(d,{}) for d in ds],counts)
    # Contract tests, not only outcome equality.
    expr = u*(a*x+y+2)+v*(b*x+z+3)+w
    check(expr,[({a:1,b:2},{})],counts,'anchored')
    check(expr,[({a:1,b:2,x:3,y:0,z:-2},{})],counts,'strict')
    check(expr,[({s.Symbol('absent'):1},{})],counts,'miss')
    check((a+x)*(b+y),[({a:1,b:2},{})],counts,'legacy')
    check(u*(a+x)+u*(b+y),[({a:1,b:2},{})],counts,'legacy')
    check(u*(a+x)+v*(b+y),[({a:1,b:2,u:0},{})],counts,'legacy')
    for e in (x/y, s.sqrt(x)+y, s.Add(x,x,evaluate=False),
              s.Mul(x,x,evaluate=False), s.Pow(x,1,evaluate=False),
              s.Integral(x+y,(x,0,1)), s.Symbol('p',positive=True)+x,
              s.Symbol('q',commutative=False)*x, s.sin(x), s.Float(1.2)*x):
        check(e,[({x:2},{})],counts,'legacy')
    check(expr,[({a:1},{'simultaneous':True}),
                ({a:x},{}),({x+y:1},{}),({a:1.5},{}),
                ([(a,b),(b,2)],{}),({a:b,b:a},{}),
                ([(a,0),(a,1)],{})],counts,'legacy')
    check((x+y)/(x-y),[({x:1,y:1},{'simultaneous':True})],counts,'legacy')
    with s.evaluate(False):
        check(expr,[({a:1},{})],counts,'legacy')
    with distribute(False):
        check(expr,[({a:1},{})],counts,'legacy')
    registry = Basic._constructor_postprocessor_mapping
    assert s.Symbol not in registry
    registry[s.Symbol] = {'Add':[lambda a:a]}
    try:
        check(expr,[({a:1},{})],counts,'legacy')
    finally:
        del registry[s.Symbol]
        clear_cache()
    # Sparse retained collisions, cancellations, constant, exact power merge.
    r = s.symbols('r:100')
    expr = s.Add(*r)+a*x+x+3
    check(expr,[({a:-1},{}) , ({a:2},{})],counts,'strict')
    expr = u*x*(a*y+z)+v*(b*z+y)
    check(expr,[({a:0,b:0},{}) , ({a:1,b:2},{})],counts,'anchored')
    print('audit',dict(counts),flush=True)


def random_check(kind,seed,n):
    counts=Counter()
    generator={'random':random_cases,'wide':wide_cases,'dense':dense_cases,'anchored':anchored_cases}[kind]
    for e,ds in generator(seed,n):
        check(e,[(d,{}) for d in ds],counts)
    print(kind,seed,n,dict(counts),flush=True)


def reported(full):
    e,ds=reported_poly(full)
    counts=Counter()
    check(e,[(d,{}) for d in ds],counts, 'strict' if full else 'anchored')
    print('reported', 'full' if full else 'partial', dict(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['audit','random','wide','dense','anchored','reported','reported-full'])
    p.add_argument('--seed',type=int,default=3414)
    p.add_argument('--n',type=int,default=600)
    a=p.parse_args()
    if a.command=='audit':audit()
    elif a.command.startswith('reported'):reported(a.command=='reported-full')
    else:random_check(a.command,a.seed,a.n)
