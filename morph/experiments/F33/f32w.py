"""F32w: isolated fallback ablations and representative exact-evaluation workloads.
AI-assisted GPT-6.2, 2026-12-19. Run with PYTHONPATH=r_base python3.13 f32w.py.
No changes to the imported source tree.
"""
from collections import Counter, defaultdict
from inspect import getsource, unwrap
from random import Random
from statistics import median
from textwrap import dedent
from time import perf_counter_ns
import argparse
import sys

import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from sympy.integrals.manualintegrate import manualintegrate

ORIGINAL = Basic._subs
PUBLIC = Basic.subs
SOURCE = dedent(getsource(ORIGINAL))
START = '''        hit = False
        args = list(self.args)
        for i, arg in enumerate(args):
            arg = arg._subs(old, new, **hints)
            if not _aresame(arg, args[i]):
                hit = True
                args[i] = arg
        if hit:'''
assert SOURCE.count(START) == 1
ALL_MODES = ('ordinary', 'identity', 'lazy', 'both', 'both-leaf', 'receiver')
MODES = ALL_MODES


def variant(mode):
    if mode == 'ordinary':
        return ORIGINAL
    lazy = mode in ('lazy', 'both', 'both-leaf')
    identity = mode in ('identity', 'both', 'both-leaf')
    predicate = 'arg is not orig and not _aresame(arg, orig)' if identity else 'not _aresame(arg, orig)'
    init = 'args = None' if lazy else 'args = list(self.args)'
    set_args = '                if args is None:\n                    args = list(self.args)\n' if lazy else '                hit = True\n'
    leader = '' if lazy else '        hit = False\n'
    leaf = ('        symbol_rule = type(old) is _W_Symbol\n' if mode == 'both-leaf' else '')
    call = ('            if symbol_rule and type(orig) is _W_Symbol:\n'
            '                arg = new if orig == old else orig\n'
            '            else:\n'
            '                arg = orig._subs(old, new, **hints)\n') if leaf else '            arg = orig._subs(old, new, **hints)\n'
    block = (leader + f'        {init}\n' + leaf +
             '        for i, orig in enumerate(self.args):\n' + call +
             f'            if {predicate}:\n' + set_args + '                args[i] = arg\n' +
             ('        if args is not None:' if lazy else '        if hit:'))
    scope = unwrap(ORIGINAL).__globals__.copy()
    scope['_W_Symbol'] = s.Symbol
    exec(compile(SOURCE.replace(START, block), '<F32w:'+mode+'>', 'exec'), scope)
    return scope['_subs']


VARIANTS = {mode: variant(mode) for mode in ALL_MODES if mode != 'receiver'}
VARIANTS['receiver'] = VARIANTS['both']
assert '_subs' not in s.Symbol.__dict__


def symbol_subs(self, old, new, **hints):
    if type(self) is s.Symbol and type(old) is s.Symbol:
        return new if self == old else self
    return Basic._subs(self, old, new, **hints)



def set_mode(mode):
    Basic._subs = VARIANTS[mode]
    if mode == 'receiver':
        s.Symbol._subs = symbol_subs
    elif '_subs' in s.Symbol.__dict__:
        del s.Symbol._subs


def flat(n, cls, kind):
    xs = s.symbols('w:'+str(n))
    a, b, u = s.symbols('a b u')
    e = cls(*xs)
    if kind == 'hit':
        return e, (xs[n//2], s.Rational(2, 3)), {}
    if kind == 'symbolic':
        return e, (xs[n//2], a+b), {}
    if kind == 'miss':
        return e, (u, s.S(2)), {}
    if kind == 'compound':
        return e, (cls(*xs[:2]), u), {}
    if kind == 'batch':
        d = {x: s.Rational(i+1, i+2) for i, x in enumerate(xs[:min(n, 24)])}
        return e, (d,), {}
    raise ValueError(kind)


def exact_poly(n, full=False):
    # Independently constructed analogue of #22240: polynomial in x,y,z
    # with exact coefficient parameters, evaluated on one-hot vectors.
    x, y, z = s.symbols('x y z')
    cs = s.symbols('c:'+str(n))
    e = s.Add(*(c*x**(i%7)*y**(i//7)*z**(i%3+1) for i,c in enumerate(cs)),
              *(x**(j+1)*s.Add(*(cs[i]*(i+1) for i in range(j,n,5))) for j in range(5)))
    ds = [dict(zip(cs, [s.S(int(i == j)) for i in range(n)])) for j in range(n if full else 1)]
    return e, ds


def dag():
    x, y, z = s.symbols('x y z')
    a = s.sin(x+y)
    for k in range(5):
        a = s.Function('f'+str(k))(a, s.cos(a), s.exp(a), z)
    return a, (x, s.Rational(2,3)), {}


def mixed(kind):
    x,y,z,u,t = s.symbols('x y z u t')
    f = s.Function('f')
    e = s.Add(*(s.sin(x+i*y)*s.exp(z*i)+f(y+i*x) for i in range(1,26)))
    if kind == 'eval':
        return e, ({x:s.Rational(2,3), y:s.S(2), z:s.S.Half},), {}
    if kind == 'rename':
        return e, (x,u), {}
    if kind == 'change':
        return e, (x+y,t), {}
    if kind == 'bound':
        e = s.Integral(e,(x,0,1))+s.Sum(f(x+y),(y,0,z))+s.Derivative(f(x),x)
        return e, (x, s.Rational(2,3)), {}
    raise ValueError(kind)


def cases():
    for n in (4,100,1000):
        for cls in (s.Add,s.Mul):
            for kind in ('hit','miss','symbolic','compound','batch'):
                if n==1000 and kind=='batch':
                    continue
                yield f'{cls.__name__}/{n}/{kind}', lambda n=n,cls=cls,kind=kind: flat(n,cls,kind)
    for kind in ('eval','rename','change','bound'):
        yield f'mixed/{kind}', lambda kind=kind: mixed(kind)
    yield 'shared-dag', dag
    for n in (24,84):
        yield f'exact-poly/{n}', lambda n=n: (lambda e, ds: (e,(ds[0],),{}))(*exact_poly(n))


def snapshot(factory):
    clear_cache()
    e,args,kw = factory()
    # First subs on a freshly built expression; construction may naturally
    # hash children or establish assumptions. Exclude construction from timing.
    clear_cache()
    return e,args,kw


def bench(reps, select=()):
    for label,factory in cases():
        if select and label not in select:
            continue
        ts = defaultdict(list)
        set_mode('ordinary')
        e,args,kw = snapshot(factory)
        want = e.subs(*args,**kw)
        for k in range(reps):
            shift = k%len(MODES)
            order = MODES[shift:]+MODES[:shift]
            for mode in order:
                set_mode(mode)
                e,args,kw = snapshot(factory)
                t = perf_counter_ns()
                result = e.subs(*args,**kw)
                elapsed = perf_counter_ns()-t
                ts[(mode,'fresh')].append(elapsed/1e6)
                assert _aresame(result,want), (label,mode,result,want)
                # Clear global caches but reuse input objects: instance facts
                # can be warm, matching the F32v diagnostic.
                clear_cache()
                t = perf_counter_ns()
                result = e.subs(*args,**kw)
                elapsed = perf_counter_ns()-t
                ts[(mode,'reused')].append(elapsed/1e6)
                assert _aresame(result,want),(label,mode)
        print(label, *(f'{stage} '+','.join(f'{median(ts[mode,stage]):.5f}' for mode in MODES)
                       for stage in ('fresh','reused')),flush=True)
    print('modes', MODES,flush=True)


class HookSymbol(s.Symbol):
    def _eval_subs(self, old, new):
        if type(old) is s.Symbol:
            return new+1
        return super()._eval_subs(old,new)


class ErrorNode(Basic):
    def _eval_subs(self, old, new):
        raise ValueError('receiver refused this substitution')


class EqualNode(Basic):
    def _eval_subs(self, old, new):
        return type(self)(*self.args)


def boundary_cases():
    x,y,z,t = s.symbols('x y z t')
    f=s.Function('f')
    a,b=s.symbols('a b', commutative=False)
    yield s.Integral(x+y,(x,0,z)), (x,2), {}
    yield s.Sum(x+y,(x,0,z)), (x,2), {}
    yield s.Lambda(x,x+y), (x,2), {}
    yield s.Derivative(f(x),x), (x,2), {}
    yield s.Derivative(f(x,y),x), (f(x,y),x*y), {}
    yield s.Subs(f(x+y), x, y), (y,z), {}
    yield s.Add(x,x,evaluate=False), (y,2), {}
    yield s.Mul(2,x,evaluate=False), (x,1), {'hack2':True}
    yield s.Pow(-x,2,evaluate=False), (-x,z), {}
    yield s.sqrt(x**2), (x,s.S(-2)), {}
    yield s.Mul(a,b,a,evaluate=False), (a,b), {}
    yield s.Piecewise((x,x>0),(y,True)), (x,-1), {}
    yield (x-1)*y, ([(x,1),(y,s.oo)],), {}
    yield (x-1)*y, ([(x,1),(y,s.oo)],), {'simultaneous':True}
    yield x+y, ([(x,y),(y,z)],), {}
    yield x+y, ([(x,y),(y,z)],), {'simultaneous':True}
    yield s.Matrix([[x,y]]), (x,2), {}
    yield s.Poly(x*y+1,x), (y,2), {}
    yield s.Float(1,3)*x, (s.Float(1,5),y), {}
    yield x+1, (x**2, y), {}
    yield x+1, (-1, y), {}
    yield s.Tuple(s.Symbol('x', positive=True),x), (x,y), {}
    # Mutable replacement / constructor postprocessors
    yield x+y, (x,s.Matrix([[1]])), {}
    yield s.Tuple(x,x), (x,s.Symbol.__xnew__(s.Symbol,'x')), {}
    yield s.Tuple(HookSymbol('h'), x), (x,2), {}
    yield s.Tuple(HookSymbol('h'), x), (x**2,2), {}
    yield s.Tuple(s.Dummy('x'),s.Wild('x'),x), (x,2), {}
    yield s.Tuple(ErrorNode(x),x), (x,2), {}
    yield s.Tuple(EqualNode(x),y), (x,2), {}
    yield s.Tuple(x,y), (x,s.Symbol('x',positive=True)), {}
    yield s.Tuple(s.Pow(x,2,evaluate=False), x), (x**2,2), {}
    yield s.Tuple(s.Symbol('x',commutative=False),x), (x,2), {}


def random_cases(seed,n):
    rng=Random(seed)
    x,y,z,t=s.symbols('x y z t')
    q=s.Symbol('q',positive=True)
    atoms=[x,y,z,t,q,s.S.Zero,s.S.One,s.S(-1),s.Rational(1,2),s.pi,s.I,s.oo]
    rules=atoms+[x+y,x*y,x**2,s.sin(x),s.Symbol('x',positive=True)]
    def make(d):
        if not d or rng.random()<.35:
            return rng.choice(atoms)
        op=rng.choice(('add','mul','heldadd','heldmul','pow','sin','exp','f'))
        a=make(d-1)
        if op=='pow': return s.Pow(a,rng.choice([2,-1,s.S.Half]),evaluate=False)
        if op=='sin': return s.sin(a,evaluate=False)
        if op=='exp': return s.exp(a,evaluate=False)
        b=make(d-1)
        if op=='f': return s.Function('g')(a,b)
        if op.endswith('add'): return s.Add(a,b,evaluate=not op.startswith('held'))
        return s.Mul(a,b,evaluate=not op.startswith('held'))
    for k in range(n):
        e=make(4)
        count = rng.choice((1,1,1,2,3))
        seq=[(rng.choice(rules),rng.choice(rules)) for _ in range(count)]
        if count==1:
            yield e,tuple(seq[0]),{}
        else:
            yield e,(seq,),{'simultaneous':rng.choice((True,False))}


def outcome(e,args,kw,mode):
    clear_cache()
    set_mode(mode)
    try:
        return ('result', e.subs(*args,**kw))
    except Exception as exc:
        return ('error',type(exc),str(exc))


def verify(seed,n):
    counts=Counter()
    for e,args,kw in (*boundary_cases(),*random_cases(seed,n)):
        want=outcome(e,args,kw,'ordinary')
        for mode in MODES[1:]:
            got=outcome(e,args,kw,mode)
            assert got[0]==want[0],(mode,e,args,kw,want,got)
            same = got==want if got[0]=='error' else _aresame(got[1],want[1])
            assert same,(mode,e,args,kw,want,got)
            counts[mode,got[0]]+=1
    print('verification seed',seed,'generated',n,'counts',dict(counts),flush=True)


def workflows():
    x,y,z=s.symbols('x y z')
    yield 'nonlinear solve', lambda: s.solve([x*y-2,x+y-3],(x,y))
    yield 'series', lambda: (s.exp(s.sin(x))/(1+x)).series(x,0,9)
    yield 'manual integration', lambda: manualintegrate(x*s.exp(x**2),x)
    yield 'rational integration', lambda: s.integrate((x**3+1)/(x**4+4),x,risch=True)
    yield 'ODE', lambda: s.dsolve(s.Derivative(s.Function('f')(x),x)-x*s.Function('f')(x))
    e,ds=exact_poly(24,True)
    yield 'exact one-hot/24', lambda: [e.subs(d) for d in ds]


def batch_bench(reps):
    for n,full in ((24,True),(84,False)):
        modes=MODES+('xreplace',)
        ts=defaultdict(list)
        set_mode('ordinary')
        clear_cache()
        e,ds=exact_poly(n,full)
        want=[e.subs(d) for d in ds]
        for k in range(reps):
            shift=k%len(modes)
            for mode in modes[shift:]+modes[:shift]:
                set_mode(mode if mode!='xreplace' else 'ordinary')
                clear_cache()
                e,ds=exact_poly(n,full)
                clear_cache()
                t=perf_counter_ns()
                got=[e.xreplace(d) for d in ds] if mode=='xreplace' else [e.subs(d) for d in ds]
                ts[mode].append((perf_counter_ns()-t)/1e6)
                assert all(_aresame(a,b) for a,b in zip(got,want)),mode
        print('one-hot',n,'vectors',len(ds),{m:round(median(ts[m]),5) for m in modes},flush=True)


def workflow_bench(reps):
    for label,fn in workflows():
        set_mode('ordinary')
        clear_cache()
        want=fn()
        ts=defaultdict(list)
        for k in range(reps):
            shift=k%len(MODES)
            for mode in MODES[shift:]+MODES[:shift]:
                set_mode(mode)
                clear_cache()
                t=perf_counter_ns()
                got=fn()
                ts[mode].append((perf_counter_ns()-t)/1e6)
                assert _aresame(got,want),(label,mode,got,want)
        print(label,{mode:round(median(ts[mode]),5) for mode in MODES},flush=True)


def workflow_profile():
    # Wall time nested public subs is counted only at the outermost
    # Basic.subs entry; this is instrumented, not a speed benchmark.
    for label,fn in workflows():
        stats=Counter()
        depth=0
        def observe(self,*args,**kw):
            nonlocal depth
            outer=depth==0
            depth+=1
            t=perf_counter_ns()
            try:
                return PUBLIC(self,*args,**kw)
            finally:
                elapsed=perf_counter_ns()-t
                depth-=1
                stats['public entries']+=1
                if outer:
                    stats['outer entries']+=1
                    stats['outer ns']+=elapsed
                    card=1 if len(args)==2 else len(args[0]) if len(args)==1 and isinstance(args[0],(dict,list,tuple)) else 'unknown'
                    stats[f'outer cardinality {card}']+=1
        set_mode('ordinary')
        clear_cache()
        Basic.subs=observe
        try:
            t=perf_counter_ns()
            fn()
            total=perf_counter_ns()-t
        finally:
            Basic.subs=PUBLIC
        print(label,'workflow_ms',round(total/1e6,3),'outer_subs_ms',round(stats['outer ns']/1e6,3),dict(stats),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['bench','verify','workflows','batch','workflow-bench'])
    p.add_argument('--reps',type=int,default=7)
    p.add_argument('--seed',type=int,default=3219)
    p.add_argument('--n',type=int,default=1200)
    p.add_argument('--modes',nargs='+',choices=ALL_MODES,default=ALL_MODES)
    p.add_argument('--select',nargs='*',default=())
    a=p.parse_args()
    MODES=tuple(a.modes)
    assert MODES[0]=='ordinary'
    print(s.__version__,sys.version.split()[0],flush=True)
    try:
        if a.command=='bench': bench(a.reps,a.select)
        elif a.command=='batch': batch_bench(a.reps)
        elif a.command=='workflow-bench': workflow_bench(a.reps)
        elif a.command=='verify': verify(a.seed,a.n)
        else: workflow_profile()
    finally:
        set_mode('ordinary')
        Basic.subs=PUBLIC
        clear_cache()
