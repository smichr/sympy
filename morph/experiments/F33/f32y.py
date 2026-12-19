"""F32y — Yield only what changes. AI-assisted GPT-6.2, 2026-12-19.
Read-only experimental sessions; no production source modifications.
PYTHONPATH=r_base python3.13 f32y.py verify|bench|audit
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random
from statistics import median
from time import perf_counter_ns
from types import MappingProxyType
import argparse
import gc
import sys
import tracemalloc

import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from sympy.core.parameters import distribute
from f32a import R, plain
import f32x as X

O=s.S.One


@dataclass(frozen=True,slots=True)
class Term:
    source: Basic
    coefficient: object
    factors: tuple
    sums: tuple


@dataclass(frozen=True,slots=True)
class Body:
    source: Basic
    terms: tuple
    required: frozenset


@dataclass(frozen=True,slots=True)
class Projection:
    keys: frozenset
    affected: frozenset
    changes: tuple


def acquire(e,stats):
    """Target-independent receiver shape. Same structural grammar as F32x.
    A symbol below any nonroot Add factor must later be supplied a value.
    No per-node support sets are kept. Nested immutable sums share by identity.
    """
    memo={}
    required=set()

    def sum_body(expr,numeric=False):
        stats['sum acquisitions']+=1
        if type(expr) is not s.Add:
            a=term_body(expr,numeric)
            return None if a is None else (a,)
        args=expr.args
        if len(args)<2:
            return None
        const=type(args[0]) in R
        if (const and not args[0]) or not X.ordered(args[1:] if const else args):
            return None
        out=[]
        seen=set()
        has_symbol=False
        for i,arg in enumerate(args):
            if type(arg) in R and not (i==0 and const):
                return None
            a=term_body(arg,numeric)
            if a is None or not a.coefficient:
                return None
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
            has_symbol |= bool(a.factors or a.sums)
            out.append(a)
        return tuple(out) if has_symbol else None

    def term_body(expr,numeric):
        stats['term acquisitions']+=1
        if type(expr) in R:
            return Term(expr,X.number(expr),(),())
        args=expr.args if type(expr) is s.Mul else (expr,)
        if type(expr) is s.Mul and len(args)<2:
            return None
        coeff=1
        has_coeff=type(args[0]) in R
        if has_coeff:
            coeff=X.number(args[0])
            if coeff in (0,1):
                return None
            args=args[1:]
        if not X.ordered(args):
            return None
        if has_coeff and len(args)==1 and type(args[0]) is s.Add:
            return None
        factors=[]
        sums=[]
        bases=set()
        for a in args:
            if plain(a):
                base,power=a,1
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
                    nested=sum_body(a,True)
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
            if numeric:
                required.add(base)
            factors.append((base,power,a))
        if not (factors or sums):
            return None
        return Term(expr,coeff,tuple(factors),tuple(sums))

    terms=sum_body(e)
    if terms is None:
        return None
    stats['bodies']+=1
    return Body(e,terms,frozenset(required))


def build_index(body,stats):
    """Optional root-argument postings, paid only by the requesting session."""
    postings=defaultdict(list)
    def support(t,seen):
        for b,_,_ in t.factors:
            seen.add(b)
        for child in t.sums:
            for a in child:
                support(a,seen)
    for i,t in enumerate(body.terms):
        seen=set()
        support(t,seen)
        for b in seen:
            postings[b].append(i)
            stats['postings']+=1
    stats['index builds']+=1
    return MappingProxyType({b:tuple(ix) for b,ix in postings.items()})


def project(body,keys,index,stats):
    if not body.required.issubset(keys):
        stats['coverage rejects']+=1
        return None
    stats['projections']+=1
    if index is None:
        hits=set()
        for i,t in enumerate(body.terms):
            stats['scanned root terms']+=1
            # Each nonroot Add factor is wholly targeted if admitted.
            if t.sums or any(b in keys for b,_,_ in t.factors):
                hits.add(i)
    else:
        hits=set()
        for key in keys:
            p=index.get(key,())
            stats['postings read']+=len(p)
            hits.update(p)
    numeric={}
    def split(t,all_numeric=False):
        targets=[]
        residual=[]
        sums=[]
        for b,p,a in t.factors:
            if all_numeric or b in keys:
                targets.append((b,p))
            else:
                residual.append(a)
        for child in t.sums:
            key=id(child)
            if key not in numeric:
                numeric[key]=tuple(split(a,True) for a in child)
            sums.append(numeric[key])
        stats['projected terms']+=1
        return X.Term(t.source,t.coefficient,tuple(targets),tuple(residual),tuple(sums))
    changes=tuple(split(body.terms[i]) for i in sorted(hits))
    return Projection(frozenset(keys),frozenset(hits),changes)


def publish(body,plan,vals,stats):
    """Native change contributions only; existing Add performs the final
    merge against borrowed unchanged terms. No new recipe for canonical Add.
    """
    if not plan.affected:
        stats['miss']+=1
        return body.source
    roots=body.source.args if type(body.source) is s.Add else (body.source,)
    if len(plan.affected)==len(roots):
        out=[]
    else:
        out=[a for i,a in enumerate(roots) if i not in plan.affected]
        stats['borrowed terms']+=len(out)
    d={}
    for t in plan.changes:
        k=X.value(t,vals,stats)
        if k:
            key=t.residual
            if key in d:
                stats['changed merges']+=1
                k+=d[key]
            if k:
                d[key]=k
            else:
                d.pop(key,None)
                stats['cancellations']+=1
    for key,v in d.items():
        c=s.Rational(v)
        if not key:
            out.append(c)
        elif c==O and len(key)==1:
            out.append(key[0])
        else:
            out.append(s.Mul(c,*key))
            stats['Mul builds']+=1
    stats['Add publications']+=1
    return s.Add(*out)


class Session:
    """Private consumer-owned body and at most one projected target set.
    Invalidated plan, not invalidated mathematical body, on changed keys.
    """
    def __init__(self,e,indexed=False,stats=None):
        self._source=e
        self.indexed=indexed
        self.stats=stats if stats is not None else Counter()
        self.attempted=False
        self.body=None
        self.index=None
        self.plan=None

    @property
    def source(self):
        return self._source

    def run(self,mapping,**kwargs):
        st=self.stats
        if kwargs or not X.safe():
            st['fallback']+=1
            return self.source.subs(mapping,**kwargs)
        vals=X.rules(mapping)
        if not vals:
            st['fallback']+=1
            return self.source.subs(mapping)
        if self.body is not None and self.body.source is not self.source:
            self.attempted=False
            self.body=self.index=self.plan=None
        if not self.attempted:
            self.body=acquire(self.source,st)
            self.attempted=True
        if self.body is None:
            st['fallback']+=1
            return self.source.subs(mapping)
        if not self.body.required.issubset(vals.keys()):
            st['coverage rejects']+=1
            st['fallback']+=1
            return self.source.subs(mapping)
        if self.plan is None or self.plan.keys!=vals.keys():
            if self.indexed and self.index is None and (self.indexed!='lazy' or self.plan is not None):
                self.index=build_index(self.body,st)
            self.plan=project(self.body,vals.keys(),self.index,st)
        else:
            st['borrowed projections']+=1
        assert self.plan is not None
        st['admitted']+=1
        return publish(self.body,self.plan,vals,st)


def x_session(e,ds,mode,stats):
    """F32x control: retain most recent target-dependent plan, including
    acquisition when target set changes. Do not claim F32x covers singles.
    """
    body=None
    out=[]
    for d in ds:
        if not X.safe():
            stats['fallback']+=1
            out.append(e.subs(d))
            continue
        vals=X.rules(d)
        if vals is None or len(vals)<2:
            stats['fallback']+=1
            out.append(e.subs(d))
            continue
        if body is None or body.keys!=vals.keys():
            body=X.compiler(e,vals.keys(),stats)
        if body is None:
            stats['fallback']+=1
            out.append(e.subs(d))
        else:
            stats['admitted']+=1
            out.append((X.reuse if mode=='x-reuse' else X.native)(body,vals,stats))
    return out


def verify(seed,n):
    rng=Random(seed)
    xs=s.symbols('x:8')
    vals=(0,1,-1,2,-3,s.Rational(2,3),s.Rational(-1,5))
    counts=Counter()
    totals=Counter()
    for i in range(n):
        if i%4==0:
            e=X.random_poly(rng,xs,rng.randint(1,12))
            required=()
        elif i%4==1:
            required=xs[:rng.randint(2,5)]
            residual=[x for x in xs if x not in required]
            e=s.Add(*(X.random_poly(rng,required,rng.randint(2,5))*X.random_poly(rng,residual,1)
                      for _ in range(rng.randint(2,6))))
        elif i%4==2:
            e=(X.random_poly(rng,xs,3)+1)*X.random_poly(rng,xs,4)
            required=()
        else:
            e=s.Add(*(s.Mul(x,x,evaluate=False) for x in xs))
            required=()
        before=s.srepr(e)
        sessions=[Session(e),Session(e,indexed=True),Session(e,indexed='lazy')]
        raw=[]
        for j in range(3):
            keys=list(dict.fromkeys((*required,*rng.sample(xs,rng.randint(1,8)))))
            rng.shuffle(keys)
            if j==2:
                keys=keys[:max(1,len(keys)//2)]
            raw.append({x:rng.choice(vals) for x in keys})
            raw.append({x:rng.choice(vals) for x in keys})
        # A,B,C then A again tests last-projection retirement.
        raw.append(raw[0])
        for d in raw:
            clear_cache()
            want=e.subs(d)
            reverse=e.subs(list(reversed(tuple(d.items()))))
            legacy_admitted=X.compiler(e,d.keys()) is not None
            for name,ss in zip(('scan','index','lazy'),sessions):
                admitted=ss.stats['admitted']
                got=ss.run(d)
                was_admitted=ss.stats['admitted']>admitted
                assert was_admitted==legacy_admitted,(seed,i,name,e,d,was_admitted,legacy_admitted)
                assert _aresame(got,want),(seed,i,name,e,d,got,want)
                if was_admitted:
                    assert _aresame(got,reverse),(seed,i,name,e,d,got,reverse)
                    counts[name,'admitted']+=1
                else:
                    counts[name,'fallback']+=1
            assert s.srepr(e)==before
        for name,ss in zip(('scan','index','lazy'),sessions):
            totals.update({(name,k):v for k,v in ss.stats.items()})
    print('seed',seed,dict(counts),'counters',dict(totals),flush=True)


def audit():
    a,b,c,x,y,z=s.symbols('a b c x y z')
    # Finite rational polynomial structure counterexample when nested sums
    # are only partially covered. The native scope must reject this.
    e=(a+1)*(b+c*(a+1))
    d={b:0,c:-1}
    want=e.subs(d)
    other=e.xreplace(d)
    assert not _aresame(want,other)
    assert s.expand(want-other)==0
    print('partial coefficient counterexample',e,d,'subs:',want,'xreplace:',other,flush=True)
    controls=[
        (e,d,{}),(x*(b+c*(a+1)),d,{}),
        (x+y,{x:0,y:0},{}),(x*y+x*z,{y:1,z:-1},{}),
        (x/y,{x:0,y:0},{}),(s.sqrt(x)+y,{x:4,y:1},{}),
        (s.Integral(x+y,(x,0,1)),{x:2,y:3},{}),
        (s.Derivative(s.Function('f')(x),x)+y,{x:2,y:3},{}),
        (s.Add(x,x,evaluate=False),{x:1,y:1},{}),
        (s.Mul(y,x,evaluate=False),{x:1,y:1},{}),
        (x+y,{x:1,y:2},{'simultaneous':True}),
        (x+y,{x:s.oo,y:0},{}),
        (x+y,{x:z,y:1},{}),(x+y,{x:True,y:1},{}),
        (x+y,[(x,1),(x,2),(y,1)],{}),
        (s.Symbol('x', positive=True)+y,{x:1,y:2},{}),
        (x+y,{a:1,b:2},{}),(x+y,{x:2},{}),
        (x+y,{x:2,y:3},{}),(x+y,{},{}),
    ]
    counts=Counter()
    for e,d,kw in controls:
        for indexed in (False,True,'lazy'):
            ss=Session(e,indexed)
            want=e.subs(d,**kw)
            got=ss.run(d,**kw)
            assert _aresame(got,want),(e,d,kw,got,want)
            counts['control']+=1
    # Retained body must respect current configuration, changed key sets
    # and new constructor hooks, and recover safely on next supported call.
    e=x+y+z
    for indexed in (False,True,'lazy'):
        ss=Session(e,indexed)
        d={x:1,y:2}
        assert _aresame(ss.run(d),e.subs(d))
        with s.evaluate(False):
            assert _aresame(ss.run(d),e.subs(d))
            counts['control']+=1
        with distribute(False):
            assert _aresame(ss.run(d),e.subs(d))
            counts['control']+=1
        registry=Basic._constructor_postprocessor_mapping
        assert s.Symbol not in registry
        registry[s.Symbol]={'Add':[lambda a:a]}
        try:
            assert _aresame(ss.run(d),e.subs(d))
            counts['control']+=1
        finally:
            del registry[s.Symbol]
            clear_cache()
        d={y:0,z:-1}
        assert _aresame(ss.run(d),e.subs(d))
        counts['control']+=1
        assert ss.stats['bodies']==1 and ss.stats['fallback']==3
        ss._source=x+y+2*z
        assert _aresame(ss.run(d),ss.source.subs(d))
        assert ss.stats['bodies']==2
        counts['control']+=1
    print('audit',dict(counts),flush=True)


def workload(label):
    if label.startswith('flat-changing') or label.startswith('flat-same') or label.startswith('flat-miss') or label.startswith('flat-one'):
        kind,n,count=label.split('/')
        n,count=int(n),int(count)
        rng=Random(3219)
        xs=s.symbols('w:'+str(n))
        e=s.Add(*(s.Integer(i+1)*x**(i%3+1)*xs[(i+1)%n] for i,x in enumerate(xs)))
        ds=[]
        first=xs[:min(4,n)]
        for j in range(count):
            if kind=='flat-changing':
                keys=rng.sample(xs,min(4,n))
            elif kind=='flat-same':
                keys=first
            elif kind=='flat-one':
                keys=[xs[j%n]]
            else:
                keys=[s.Symbol('absent'+str(j)),s.Symbol('absent'+str(j+1))]
            ds.append({x:s.Rational(rng.randint(-3,3),rng.randint(1,5)) for x in keys})
        return e,ds
    if label=='reported/mixed-keys':
        e,ds=X.reported_poly(False)
        baseline=ds[0]
        # Keep compulsory coefficient keys, add missing residual keys or
        # harmless extras, varying key sets without changing eligibility.
        keys=tuple(baseline)
        x,y,z=s.symbols('x y z')
        rng=Random(12)
        out=[]
        for j in range(12):
            d={k:s.Integer(rng.randint(-2,2)) for k in keys}
            if j%3==1: d[x]=s.S(2)
            elif j%3==2: d[y]=s.S(1);d[z]=s.S(-1)
            out.append(d)
        return e,out
    return X.workload(label)


def bench(reps,select,modes=('ordinary','xreplace','x-native','x-reuse','y-scan','y-index','y-lazy')):
    labels=('onehot/24/all','reported/84/all','reported/mixed-keys',
            'rational/84','flat/1000','flat-changing/1000/12',
            'flat-same/1000/12','flat-miss/1000/12','flat-one/1000/12',
            'flat-changing/100/12','partial-coeff/24')
    for label in labels:
        if select and label not in select:
            continue
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        active=modes if all(_aresame(e.xreplace(d),w) for d,w in zip(ds,want)) else tuple(m for m in modes if m!='xreplace')
        times=defaultdict(list); total=Counter()
        for j in range(reps):
            shift=j%len(active)
            for mode in active[shift:]+active[:shift]:
                clear_cache()
                e,ds=workload(label)
                clear_cache()
                local=Counter()
                start=perf_counter_ns()
                if mode=='ordinary':
                    got=[e.subs(d) for d in ds]
                elif mode=='xreplace':
                    got=[e.xreplace(d) for d in ds]
                elif mode.startswith('x-'):
                    got=x_session(e,ds,mode,local)
                else:
                    sess=Session(e,'lazy' if mode=='y-lazy' else mode=='y-index',local)
                    got=[sess.run(d) for d in ds]
                times[mode].append((perf_counter_ns()-start)/1e6)
                assert all(_aresame(a,b) for a,b in zip(got,want)),(label,mode)
                total.update({(mode,k):v for k,v in local.items()})
        print(label,len(ds),'ms',{mode:round(median(times[mode]),5) for mode in active},
              'stats',dict(total),flush=True)


def memory(reps):
    # Allocation diagnostic: input and dictionary already exist; acquire
    # body/optional index/first projection under tracemalloc. Includes
    # local stats/cache allocations; not RSS and not a lifetime estimate.
    for label in ('reported/84/all','flat-changing/1000/12'):
        for mode in ('x','y-scan','y-index'):
            rows=[]
            for _ in range(reps):
                clear_cache()
                e,ds=workload(label)
                clear_cache()
                vals=X.rules(ds[0])
                gc.collect()
                st=Counter()
                tracemalloc.start()
                try:
                    if mode=='x':
                        b=X.compiler(e,vals.keys(),st)
                        body_end=tracemalloc.get_traced_memory()[0]
                        index_end=body_end
                        p=None
                    else:
                        b=acquire(e,st)
                        body_end=tracemalloc.get_traced_memory()[0]
                        idx=build_index(b,st) if mode=='y-index' else None
                        index_end=tracemalloc.get_traced_memory()[0]
                        p=project(b,vals.keys(),idx,st)
                    current,peak=tracemalloc.get_traced_memory()
                    assert b is not None and (mode=='x' or p is not None)
                    rows.append((body_end,index_end,current,peak))
                finally:
                    tracemalloc.stop()
                    del b,p
                    if mode!='x': del idx
            print(label,mode,'KiB body,body+index,total retained,peak',
                  tuple(round(median(row[j] for row in rows)/1024,2) for j in range(4)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['verify','bench','audit','memory'])
    p.add_argument('--seed',type=int,default=3219)
    p.add_argument('--n',type=int,default=300)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--select',nargs='*',default=())
    p.add_argument('--modes',nargs='+',default=('ordinary','xreplace','x-native','x-reuse','y-scan','y-index','y-lazy'))
    a=p.parse_args()
    print(s.__version__,sys.version.split()[0],flush=True)
    if a.command=='verify': verify(a.seed,a.n)
    elif a.command=='audit': audit()
    elif a.command=='memory': memory(a.reps)
    else: bench(a.reps,a.select,a.modes)
