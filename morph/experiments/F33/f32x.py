"""F32x — Exact evaluation, read-only experiment. AI-assisted GPT-6.2.
Run PYTHONPATH=r_base python3.13 f32x.py verify|bench.
No production modifications. Dictionary-only public-shaped experimental wrapper.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from random import Random
from statistics import median
from time import perf_counter_ns
from pathlib import Path
import ast
import operator
import argparse
import sys

import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from sympy.core.parameters import global_parameters as gp, distribute
from itertools import product
from f32w import exact_poly
from f32a import R, plain

O=s.S.One
Z=s.S.Zero
ADMITTED=(s.Add,s.Mul,s.Pow,s.Symbol,*R)
REJECT=object()


def safe():
    return gp.evaluate and gp.distribute and not any(
        {'Add','Mul','Pow'}.intersection(m) and any(issubclass(t,k) for t in ADMITTED)
        for k,m in Basic._constructor_postprocessor_mapping.items())


def number(x):
    return int(x.p) if x.q==1 else Fraction(int(x.p),int(x.q))


def rules(mapping):
    # Do not silently change input coercion for unusual mappings or types.
    if type(mapping) is not dict:
        return None
    vals={}
    for k,v in mapping.items():
        if not plain(k):
            return None
        if type(v) is int:
            vals[k]=v
        elif type(v) in R:
            vals[k]=number(v)
        else:
            return None
    return vals


@dataclass(frozen=True,slots=True)
class Term:
    source: Basic
    coefficient: int | Fraction
    targets: tuple
    residual: tuple
    sums: tuple


@dataclass(frozen=True,slots=True)
class Body:
    source: Basic
    terms: tuple
    keys: frozenset
    hit: bool


def ordered(args):
    return all(Basic.compare(a,b)<0 for a,b in zip(args,args[1:]))


def compiler(e,keys,stats=None):
    """Admit only canonical-form monomials and wholly targeted nested sums.

    Input term = rational * product of positive powers of plain symbols
    * product of nested sums, all of whose symbols are targets. Nested
    coefficient sums have same term grammar. No residual Add inside a
    product, inverse, opaque class or assumed symbol. No numeric-only
    held composite. Preserve canonical untouched nodes on misses. Never
    construct SymPy expressions during acquisition.
    """
    st=stats if stats is not None else Counter()
    memo={}
    hit=False

    def terms(expr,numeric=False):
        nonlocal hit
        st['sum acquisitions']+=1
        if type(expr) is not s.Add:
            a=term(expr)
            if a is None or (numeric and a.residual):
                return None
            return (a,)
        args=expr.args
        if len(args)<2:
            return None
        # Add puts the constant first independently of term ordering.
        const=type(args[0]) in R
        if (const and not args[0]) or not ordered(args[1:] if const else args):
            return None
        out=[]
        seen=set()
        has_symbol=False
        for i,arg in enumerate(args):
            if type(arg) in R and not (i==0 and const):
                return None
            a=term(arg)
            if a is None or (numeric and a.residual) or not a.coefficient:
                return None
            # Decomposition already checks factor ordering, uniqueness.
            # Key without numerical coefficient establishes distinct terms.
            if type(arg) is s.Mul:
                raw=arg.args
                key=raw[1:] if type(raw[0]) in R else raw
            elif type(arg) in R:
                key=()
            else:
                key=(arg,)
            if key in seen:
                return None
            seen.add(key)
            has_symbol |= bool(a.targets or a.residual or a.sums)
            out.append(a)
        if not has_symbol:
            return None
        return tuple(out)

    def term(expr):
        nonlocal hit
        st['term acquisitions']+=1
        if type(expr) in R:
            return Term(expr,number(expr),(),(),())
        args=expr.args if type(expr) is s.Mul else (expr,)
        if type(expr) is s.Mul and len(args)<2:
            return None
        coeff=1
        has_coeff=type(args[0]) in R
        if has_coeff:
            coeff=number(args[0])
            if coeff in (0,1):
                return None
            args=args[1:]
        if not ordered(args):
            return None
        if has_coeff and len(args)==1 and type(args[0]) is s.Add:
            # ordinary Mul would distribute rational * Add in this case.
            return None
        targets=[]
        residual=[]
        sums=[]
        bases=set()
        for a in args:
            if plain(a):
                base=a
                power=1
            elif type(a) is s.Pow:
                base,p=a.args
                if not plain(base) or type(p) not in R or not p.is_Integer or p<2:
                    return None
                power=int(p)
            elif type(a) is s.Add and type(expr) is s.Mul:
                if a in bases:
                    return None
                bases.add(a)
                cache_key=id(a)
                if cache_key not in memo:
                    nested=terms(a,True)
                    if nested is None:
                        return None
                    memo[cache_key]=nested
                sums.append(memo[cache_key])
                continue
            else:
                return None
            if base in bases:
                return None
            bases.add(base)
            if base in keys:
                targets.append((base,power))
                hit=True
            else:
                residual.append(a)
        if not (targets or residual or sums):
            return None
        return Term(expr,coeff,tuple(targets),tuple(residual),tuple(sums))

    ts=terms(e)
    if ts is None:
        return None
    return Body(e,ts,frozenset(keys),hit)


def value(t,vals,stats):
    v=t.coefficient
    for base,power in t.targets:
        n=vals[base]
        if not n:
            stats['zero short circuits']+=1
            return 0
        if n!=1:
            v*=n**power if power!=1 else n
    for terms in t.sums:
        n=sum(value(a,vals,stats) for a in terms)
        if not n:
            stats['zero short circuits']+=1
            return 0
        v*=n
    return v


def native(body,vals,stats=None):
    st=stats if stats is not None else Counter()
    if not body.hit:
        st['miss']+=1
        return body.source
    d={}
    for t in body.terms:
        k=value(t,vals,st)
        if k:
            key=t.residual
            if key in d:
                st['merges']+=1
                k+=d[key]
            if k:
                d[key]=k
            else:
                d.pop(key,None)
                st['cancellations']+=1
    out=[]
    for key,v in d.items():
        c=s.Rational(v)
        if not key:
            out.append(c)
        elif c==O and len(key)==1:
            out.append(key[0])
        else:
            out.append(s.Mul(c,*key))
            st['Mul builds']+=1
    st['Add publications']+=1
    return s.Add(*out)


def reuse(body,vals,stats=None):
    st=stats if stats is not None else Counter()
    if not body.hit:
        st['miss']+=1
        return body.source
    d={}
    for t in body.terms:
        k=value(t,vals,st)
        if k:
            key=t.residual
            orig=t.source if not (t.targets or t.sums) else None
            if key in d:
                st['merges']+=1
                k+=d[key][0]
                orig=None
            if k:
                d[key]=(k,orig)
            else:
                d.pop(key,None)
                st['cancellations']+=1
    out=[]
    for key,(v,orig) in d.items():
        if orig is not None:
            out.append(orig)
            st['borrowed terms']+=1
        else:
            c=s.Rational(v)
            if not key:
                out.append(c)
            elif c==O and len(key)==1:
                out.append(key[0])
            else:
                out.append(s.Mul(c,*key))
                st['Mul builds']+=1
    st['Add publications']+=1
    return s.Add(*out)


def run(e,mapping,mode='native',body=None,stats=None,**kwargs):
    st=stats if stats is not None else Counter()
    if kwargs or not safe():
        st['fallback']+=1
        return e.subs(mapping,**kwargs)
    vals=rules(mapping)
    if vals is None or len(vals)<2:
        st['fallback']+=1
        return e.subs(mapping)
    if body is None or body.source is not e or body.keys!=vals.keys():
        body=compiler(e,vals.keys(),st)
    if body is None:
        st['fallback']+=1
        return e.subs(mapping)
    st['admitted']+=1
    if mode=='checked-xreplace':
        return e.xreplace({k:s.Rational(v) for k,v in vals.items()})
    return reuse(body,vals,st) if mode=='reuse' else native(body,vals,st)


def random_poly(rng,xs,n):
    terms=[]
    for _ in range(n):
        v=rng.choice((-3,-2,-1,0,1,2,s.Rational(1,3)))
        for x in rng.sample(xs,rng.randint(0,min(4,len(xs)))):
            v*=x**rng.randint(1,4)
        terms.append(v)
    return s.Add(*terms)


def verify(seed,n):
    rng=Random(seed)
    xs=s.symbols('x:8')
    values=[0,1,-1,2,-3,s.Rational(2,3),s.Rational(-1,5)]
    st=Counter()
    checked=Counter()
    for i in range(n):
        targets=set(rng.sample(xs,rng.randint(2,8)))
        # Ordered list and dict, distinct targets; order may differ.
        ks=sorted(targets,key=s.default_sort_key);rng.shuffle(ks)
        mapping={x:rng.choice(values) for x in ks}
        if i%3==0:
            e=random_poly(rng,xs,rng.randint(1,10))
        elif i%3==1:
            # Factored coefficient terms with wholly mapped factors.
            gs=sorted(targets,key=s.default_sort_key)
            residual=[x for x in xs if x not in targets]
            e=s.Add(*(random_poly(rng,gs,rng.randint(2,5))*random_poly(rng,residual,1)
                      for _ in range(rng.randint(2,6))))
        else:
            # General unexpanded input: rejection permitted.
            e=(random_poly(rng,xs,3)+1)*random_poly(rng,xs,4)
        original=s.srepr(e)
        ds=[mapping]
        if i%4==0:
            ds += [dict(list(mapping.items())[:j]) for j in range(2,len(mapping))]
        for d in ds:
            clear_cache()
            want=e.subs(d)
            ordered_want=e.subs(list(d.items()))
            for mode in ('native','checked-xreplace','reuse'):
                local=Counter()
                got=run(e,d,mode,stats=local)
                assert _aresame(got,want),(seed,i,mode,e,d,got,want,local)
                if local['admitted']:
                    assert _aresame(got,ordered_want),(seed,i,mode,e,d,got,ordered_want)
                    checked[mode,'admitted']+=1
                else:
                    checked[mode,'fallback']+=1
                st.update(local)
            assert s.srepr(e)==original
    x,y,z,t=xs[:4]
    special=[
        (x+y,{x:0,y:0},{}),
        (x*y+x*z,{y:2,z:-2},{}),
        (x*y+x*z,{y:1,z:1},{}),
        (x*y**2+x**2*y,{x:0,y:0},{}),
        (x*y+x*z+1,{x:0,t:1},{}),
        ((x+y)*z,{x:2,y:-2},{}),
        (z*(x+y)+x*z,{x:2,y:3},{}),
        (z*(x+y)+t*(x+y),{x:2,y:3},{}),
        ((x+y)*(x+2*y)*z,{x:2,y:3},{}),
        (x*y,( {x:0,y:s.oo}),{}),
        ((x-1)*y,{x:1,y:s.oo},{}),
        (x/y,{x:0,y:0},{}),
        (s.sqrt(x)+y,{x:4,y:2},{}),
        (s.Integral(x+y,(x,0,1)),{x:2,y:3},{}),
        (x+s.Derivative(s.Function('f')(y),y),{x:2,y:3},{}),
        (s.Add(x,x,evaluate=False),{x:1,y:2},{}),
        (s.Mul(y,x,evaluate=False),{x:1,y:2},{}),
        (s.Mul(x,x,evaluate=False),{x:2,y:1},{}),
        (s.Pow(x,1,evaluate=False)+y,{x:3,y:1},{}),
        (s.Add(s.Integer(1),s.Integer(2),evaluate=False)*x,{x:2,y:3},{}),
        (s.Mul(2,x+y,evaluate=False),{x:2,y:3},{}),
        (x+y,{x:s.Float(.5),y:1},{}),
        (x+y,{x:s.Rational(1,3),y:2},{'simultaneous':True}),
        (x+y,[(x,1),(x,2),(y,3)],{}),
        (x+y,{x:2,y:z},{}),
        (x+y,{x+1:2,y:1},{}),
        (s.Symbol('a',positive=True)+x,{x:2,y:1},{}),
        (s.Mul(x,z,evaluate=False),{y:2,t:1},{}),
        (x+y,{z:2,t:1},{}),
        (s.Symbol('u'),{x:0,y:1},{}),
    ]
    for e,d,kw in special:
        for mode in ('native','checked-xreplace','reuse'):
            local=Counter()
            try: want=e.subs(d,**kw)
            except Exception as exc:
                try: run(e,d,mode,stats=local,**kw)
                except Exception as got:
                    assert type(got) is type(exc) and str(got)==str(exc),(got,exc)
                else: raise AssertionError((mode,e,d,'expected exception'))
            else:
                got=run(e,d,mode,stats=local,**kw)
                assert _aresame(got,want),(mode,e,d,kw,got,want,local)
            checked[mode,'control']+=1
            st.update(local)
    with s.evaluate(False):
        e=x+y
        for mode in ('native','checked-xreplace','reuse'):
            local=Counter()
            d={x:2,y:3}
            assert _aresame(run(e,d,mode,stats=local),e.subs(d))
            assert local['fallback']==1
            checked[mode,'control']+=1
    print('seed',seed,dict(checked),'counters',dict(st),flush=True)


def audit():
    x,y,z=s.symbols('x y z')
    modes=('native','checked-xreplace','reuse')
    # Small exhaustive finite rational palette, including held polynomial
    # shapes, expanded and coefficient-factored forms, cancellation.
    basis=(x,y,z,x*y,x*z,y*z,x**2,y**2,z**2,1)
    exprs=set()
    for a,b in product(basis,repeat=2):
        exprs.update((s.Add(a,b),s.Add(a,-b),s.Mul(a,b),
                      z*s.Add(a,b),z*s.Add(a,-b),
                      s.Add(a,b,evaluate=False),s.Mul(a,b,evaluate=False)))
    total=Counter()
    for e in sorted(exprs,key=s.default_sort_key):
        for a,b in product((0,1,-1,s.S.Half),repeat=2):
            d={x:a,y:b}
            clear_cache()
            want=e.subs(d)
            other=e.subs([(y,b),(x,a)])
            for mode in modes:
                local=Counter()
                got=run(e,d,mode,stats=local)
                assert _aresame(got,want),(e,d,mode,got,want)
                if local['admitted']:
                    assert _aresame(got,other),(e,d,mode,got,other)
                    total['admitted']+=1
                else: total['fallback']+=1
    e=x+y+z; d={x:1,y:2}
    with distribute(False):
        for mode in modes:
            st=Counter()
            assert _aresame(run(e,d,mode,stats=st),e.subs(d)) and st['fallback']==1
            total['control']+=1
    # A downstream constructor hook can change after a body is prepared.
    # Do not use the retained body if the environment now rejects it.
    plan=compiler(e,d.keys())
    assert plan is not None
    registry=Basic._constructor_postprocessor_mapping
    assert s.Symbol not in registry
    registry[s.Symbol]={'Add':[lambda a:a]}
    try:
        for mode in modes:
            st=Counter()
            assert _aresame(run(e,d,mode,body=plan,stats=st),e.subs(d)) and st['fallback']==1
            total['control']+=1
    finally:
        del registry[s.Symbol]
        clear_cache()
    # Source/key identity validation on retained bodies.
    for wrong in ({x:1,z:2},{x:1,y:2,z:3}):
        assert _aresame(run(e,wrong,body=plan),e.subs(wrong))
        total['control']+=1
    e2=x+y+2*z
    assert _aresame(run(e2,d,body=plan),e2.subs(d))
    total['control']+=1
    print('exhaustive exprs',len(exprs), 'counts',dict(total),flush=True)


def reported_poly(full):
    # Reproduce only the arithmetic expression reported in #22240, not
    # the reporter's executable script. Interpret a restricted AST.
    x,y,z=s.symbols('x y z')
    cs=s.symbols('uk_:84')
    env={a.name:a for a in (x,y,z,*cs)}
    ops={ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Pow:operator.pow}
    def expression(node):
        if isinstance(node,ast.Name):
            return env[node.id]
        if isinstance(node,ast.Constant) and type(node.value) is int:
            return s.Integer(node.value)
        if isinstance(node,ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](expression(node.left),expression(node.right))
        if isinstance(node,ast.UnaryOp) and type(node.op) is ast.USub:
            return -expression(node.operand)
        raise ValueError(ast.dump(node))
    path=Path(__file__).with_name('F32x_issue22240_expr.txt')
    e=expression(ast.parse(path.read_text(),mode='eval').body)
    ds=[{c:s.S(int(i==j)) for i,c in enumerate(cs)} for j in range(84 if full else 1)]
    return e,ds


def workload(label):
    if label.startswith('reported'):
        return reported_poly(label.endswith('/all'))

    if label.startswith('onehot'):
        n=int(label.split('/')[1])
        e,ds=exact_poly(n,full=label.endswith('/all'))
        return e,ds
    if label.startswith('rational'):
        n=int(label.split('/')[1])
        e,ds=exact_poly(n)
        rng=Random(3219)
        return e,[{k:s.Rational(rng.randint(-3,3),rng.randint(1,5)) for k in ds[0]}]
    if label.startswith('partial-coeff'):
        n=int(label.split('/')[1])
        e,ds=exact_poly(n)
        return e,[dict(list(ds[0].items())[:n//2])]
    if label.startswith('flat'):
        n=int(label.split('/')[1])
        rng=Random(3201)
        xs=s.symbols('x:'+str(n))
        e=s.Add(*(s.Integer(i+1)*x**(i%3+1)*xs[(i+1)%n] for i,x in enumerate(xs)))
        k=min(n,24)
        return e,[{x:s.Rational(rng.randint(-3,3),rng.randint(1,5)) for x in xs[:k]}]
    if label.startswith('miss'):
        n=int(label.split('/')[1])
        xs=s.symbols('x:'+str(n))
        return s.Add(*xs),[{s.Symbol('u'):2,s.Symbol('v'):3}]
    raise ValueError(label)


def bench(reps,select=(),modes=('ordinary','xreplace','checked-xreplace','native','borrowed')):
    labels=('onehot/24/all','onehot/84/one','onehot/84/all',
            'rational/24','rational/84','flat/4','flat/100','flat/1000',
            'miss/4','miss/1000','partial-coeff/24','reported/84/one','reported/84/all')
    for label in labels:
        if select and label not in select:
            continue
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        # Only time xreplace when actual outputs agree.
        eq=all(_aresame(e.xreplace(d),w) for d,w in zip(ds,want))
        active=modes if eq else tuple(m for m in modes if m!='xreplace')
        st=Counter()
        times=defaultdict(list)
        for j in range(reps):
            shift=j%len(active)
            for mode in active[shift:]+active[:shift]:
                clear_cache()
                e,ds=workload(label)
                clear_cache()
                local=Counter()
                t=perf_counter_ns()
                if mode=='ordinary':
                    got=[e.subs(d) for d in ds]
                elif mode=='xreplace':
                    got=[e.xreplace(d) for d in ds]
                elif mode in ('borrowed','retained-reuse'):
                    # Acquisition and validation charged once, not free.
                    vals=rules(ds[0])
                    body=compiler(e,vals.keys(),local) if vals is not None and safe() else None
                    got=[run(e,d,'reuse' if mode=='retained-reuse' else 'native',body=body,stats=local) for d in ds]
                else:
                    got=[run(e,d,mode,stats=local) for d in ds]
                times[mode].append((perf_counter_ns()-t)/1e6)
                assert all(_aresame(a,b) for a,b in zip(got,want)),(label,mode,got,want)
                st.update({(mode,k):v for k,v in local.items()})
        print(label,len(ds),'ms',{m:round(median(times[m]),5) for m in active},
              'stats',dict(st),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['verify','bench','audit'])
    p.add_argument('--seed',type=int,default=3219)
    p.add_argument('--n',type=int,default=300)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--select',nargs='*',default=())
    p.add_argument('--modes',nargs='+',default=('ordinary','xreplace','checked-xreplace','native','borrowed','reuse','retained-reuse'))
    a=p.parse_args()
    print(s.__version__,sys.version.split()[0],flush=True)
    if a.command=='verify': verify(a.seed,a.n)
    elif a.command=='audit': audit()
    else: bench(a.reps,a.select,a.modes)
