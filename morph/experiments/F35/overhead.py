"""Portable F35 cold/retained and warm-cache overhead checks.

AI-assisted (GPT-6.2). Run on Linux or Windows with the F34 directory
and the intended SymPy checkout on PYTHONPATH. No production patch.
"""
from statistics import median
from time import perf_counter_ns
import argparse
import platform
import sys

import sympy as s
from sympy.core.basic import _aresame
from sympy.core.cache import clear_cache
from morph import Session
from workloads import reported_poly


def cases():
    x,y,z,a,b=s.symbols('x y z a b')
    u=s.symbols('u:200')
    yield 'symbol pair', x, (x,2), {x:2}
    yield 'tiny pair', x+y, (x,2), {x:2}
    yield 'tiny dict', x*y+z, ({x:2,y:3},), {x:2,y:3}
    yield 'float fallback dict', x+y, ({x:1.2},), {x:1.2}
    yield 'symbol change fallback dict', x*y+z, ({x:a,y:b},), {x:a,y:b}
    yield 'coupled fallback dict', x*y+z, ({x:y,y:2},), {x:y,y:2}
    yield 'compound fallback dict', x**2+x+1, ({x**2:3},), {x**2:3}
    yield 'flat sparse 20', a*x+s.Add(*u[:20])+y, (a,2), {a:2}
    yield 'flat sparse 200', a*x+s.Add(*u)+y, (a,2), {a:2}
    e=s.Add(*(u[i]*(i+a*x+y) for i in range(40)))
    yield 'anchored 40', e, (a,2), {a:2}
    e,ds=reported_poly(False)
    yield 'reported single partial', e, (ds[0],), ds[0]


def bench(reps):
    print('ENV',platform.platform(),sys.version,s.__version__,s.__file__)
    for name,e,args,d in cases():
        clear_cache()
        want=e.subs(*args)
        pool={m:[] for m in ('ordinary','cold','retained','ordinary cached','retained cached')}
        ss=Session(e)
        result=ss.run(d)
        assert _aresame(result,want),(name,result,want)
        path=ss.last_path
        modes=list(pool)
        for i in range(reps):
            for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
                clear_cache()
                if mode=='ordinary cached':
                    e.subs(*args)
                elif mode=='retained cached':
                    ss.run(d)
                t=perf_counter_ns()
                if mode.startswith('ordinary'):
                    got=e.subs(*args)
                elif mode=='cold':
                    got=Session(e).run(d)
                else:
                    got=ss.run(d)
                pool[mode].append((perf_counter_ns()-t)/1000)
                assert _aresame(got,want)
        print(name,path,'us',{m:round(median(v),3) for m,v in pool.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reps',type=int,default=11)
    bench(p.parse_args().reps)
