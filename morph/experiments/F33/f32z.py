"""F32z — Zero-copy views and experimental polynomial equivalence.
AI-assisted GPT-6.2, 2026-12-19. No production modifications.
Strict view preserves F32y admission. Relaxed view is a research-only
semantic experiment, not a proposed silent change to public subs.
PYTHONPATH=r_base python3.13 f32z.py verify|audit|bench|memory
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random
from statistics import median
from time import perf_counter_ns
import argparse
import gc
import sys
import tracemalloc

import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from sympy.core.parameters import distribute
from f32a import R
import f32x as X
import f32y as Y

MISSING=object()
O=s.S.One


@dataclass(frozen=True,slots=True)
class View:
    keys: frozenset
    affected: frozenset
    complete: bool


def view(body,keys,index,stats,relax):
    complete=body.required.issubset(keys)
    if not complete and not relax:
        stats['coverage rejects']+=1
        return None
    stats['views']+=1
    if not complete:
        stats['partial views']+=1
    if index is not None:
        hits=set()
        for key in keys:
            p=index.get(key,())
            stats['postings read']+=len(p)
            hits.update(p)
    else:
        memo={}
        def has_hit(t):
            if any(b in keys for b,_,_ in t.factors):
                return True
            for child in t.sums:
                if complete:
                    return True
                ident=id(child)
                if ident not in memo:
                    memo[ident]=any(has_hit(a) for a in child)
                if memo[ident]:
                    return True
            return False
        hits=set()
        for i,t in enumerate(body.terms):
            stats['scanned root terms']+=1
            if has_hit(t):
                hits.add(i)
    # Only positions and keys; no target/residual tuples or copied terms.
    return View(frozenset(keys),frozenset(hits),complete)


def numeric(t,vals,st):
    v=t.coefficient
    for b,p,_ in t.factors:
        n=vals[b]
        if not n:
            st['zero short circuits']+=1
            return 0
        if n!=1:
            v*=n**p if p!=1 else n
    for child in t.sums:
        n=sum(numeric(a,vals,st) for a in child)
        if not n:
            st['zero short circuits']+=1
            return 0
        v*=n
    return v


def full_term(t,vals,st):
    v=t.coefficient
    rest=[]
    for b,p,a in t.factors:
        n=vals.get(b,MISSING)
        if n is MISSING:
            rest.append(a)
        elif not n:
            st['zero short circuits']+=1
            return 0,()
        elif n!=1:
            v*=n**p if p!=1 else n
    for child in t.sums:
        n=sum(numeric(a,vals,st) for a in child)
        if not n:
            st['zero short circuits']+=1
            return 0,()
        v*=n
    return v,tuple(rest)


def emit(d,out,st):
    for key,v in d.items():
        c=s.Rational(v)
        if not key:
            out.append(c)
        elif c==O and len(key)==1:
            out.append(key[0])
        else:
            out.append(s.Mul(c,*key))
            st['Mul builds']+=1


def add_contribution(d,v,key,st):
    if v:
        if key in d:
            st['changed merges']+=1
            v+=d[key]
        if v:
            d[key]=v
        else:
            d.pop(key,None)
            st['cancellations']+=1


def publish_full(body,projection,vals,st):
    if not projection.affected:
        st['miss']+=1
        return body.source
    roots=body.source.args if type(body.source) is s.Add else (body.source,)
    out=[] if len(projection.affected)==len(roots) else [
        a for i,a in enumerate(roots) if i not in projection.affected]
    st['borrowed terms']+=len(out)
    d={}
    for i in sorted(projection.affected):
        v,key=full_term(body.terms[i],vals,st)
        add_contribution(d,v,key,st)
    emit(d,out,st)
    st['Add publications']+=1
    return s.Add(*out)


@dataclass(frozen=True,slots=True)
class Contribution:
    coefficient: object
    factors: tuple


def publish_partial(body,projection,vals,st,handoff=False):
    """Work only in the admitted rational polynomial grammar. A partial
    coefficient sum yields a number, an unchanged existing Add, or a
    newly evaluated residual expression. No polynomial expansion/factoring
    or expensive equivalence check is performed on the actual fast path.
    Legacy structural equivalence is NOT guaranteed in this mode.
    """
    if not projection.affected:
        st['miss']+=1
        return body.source
    memo={}
    def term(t):
        v=t.coefficient
        residual=[]
        changed=False
        for b,p,a in t.factors:
            n=vals.get(b,MISSING)
            if n is MISSING:
                residual.append(a)
            else:
                changed=True
                if not n:
                    st['zero short circuits']+=1
                    return 0,(),True
                if n!=1:
                    v*=n**p if p!=1 else n
        if t.sums:
            # Borrow the exact nested Add source from its parent's args.
            # Y acquisition traverses those Add factors in this same order.
            originals=(a for a in t.source.args if type(a) is s.Add)
            for child,source in zip(t.sums,originals,strict=True):
                ident=id(child)
                if ident not in memo:
                    memo[ident]=sum_body(child,source)
                else:
                    st['borrowed child results']+=1
                n,hit=memo[ident]
                changed |= hit
                if isinstance(n,Contribution):
                    if not n.coefficient:
                        st['zero short circuits']+=1
                        return 0,(),True
                    v*=n.coefficient
                    residual.extend(n.factors)
                elif type(n) in R:
                    k=X.number(n)
                    if not k:
                        st['zero short circuits']+=1
                        return 0,(),True
                    v*=k
                else:
                    residual.append(n)
        return v,tuple(residual),changed

    def sum_body(terms,source):
        out=[]
        d={}
        changed=False
        for t in terms:
            v,key,hit=term(t)
            if hit:
                changed=True
                add_contribution(d,v,key,st)
            else:
                out.append(t.source)
        if not changed:
            return source,False
        st['borrowed terms']+=len(out)
        if handoff and not out and len(d)<=1:
            # An entirely affected Add collapsed to one contribution (or
            # zero); relay its native coefficient/factors, not an Expr.
            key,v=next(iter(d.items())) if d else ((),0)
            st['native sum handoffs']+=1
            return Contribution(v,key),True
        emit(d,out,st)
        st['Add publications']+=1
        return s.Add(*out),True

    roots=body.source.args if type(body.source) is s.Add else (body.source,)
    out=[] if len(projection.affected)==len(roots) else [
        a for i,a in enumerate(roots) if i not in projection.affected]
    st['borrowed terms']+=len(out)
    d={}
    for i in sorted(projection.affected):
        v,key,hit=term(body.terms[i])
        if hit:
            add_contribution(d,v,key,st)
        else:
            # A projected root must really have a hit. Keep this guard
            # to avoid reconstructing if a future projection overshoots.
            out.append(body.terms[i].source)
            st['borrowed terms']+=1
    emit(d,out,st)
    st['Add publications']+=1
    return s.Add(*out)


class Session:
    """One source, one target-independent body, one view; optional index."""
    def __init__(self,e,relax=False,indexed='lazy',stats=None,handoff=False):
        self._source=e
        self.relax=relax
        self.handoff=handoff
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
            self.body=Y.acquire(self.source,st)
            self.attempted=True
        if self.body is None:
            st['fallback']+=1
            return self.source.subs(mapping)
        if not self.relax and not self.body.required.issubset(vals.keys()):
            st['coverage rejects']+=1
            st['fallback']+=1
            return self.source.subs(mapping)
        if self.plan is None or self.plan.keys!=vals.keys():
            if self.indexed and self.index is None and (self.indexed!='lazy' or self.plan is not None):
                self.index=Y.build_index(self.body,st)
            self.plan=view(self.body,vals.keys(),self.index,st,self.relax)
        else:
            st['borrowed views']+=1
        assert self.plan is not None
        st['admitted']+=1
        if self.plan.complete:
            return publish_full(self.body,self.plan,vals,st)
        st['partial calls']+=1
        return publish_partial(self.body,self.plan,vals,st,self.handoff)


def poly_equal(a,b):
    """Verification-only exact polynomial oracle. No simplification by
    arbitrary equality heuristics, numerical sampling, or tolerance.
    """
    if _aresame(a,b):
        return True
    gens=tuple(sorted(a.free_symbols | b.free_symbols,key=s.default_sort_key))
    if not gens:
        return a-b==0
    return s.Poly(a,*gens,domain=s.QQ)==s.Poly(b,*gens,domain=s.QQ)


def classify(got,want,relaxed,counts,label):
    if _aresame(got,want):
        counts['structure']+=1
    else:
        assert relaxed,(label,got,want,'structural difference on strict path')
        assert poly_equal(got,want),(label,got,want,'mathematical difference')
        counts['equivalent different structure']+=1


def verify(seed,n,handoff=False):
    rng=Random(seed)
    xs=s.symbols('x:8')
    values=(0,1,-1,2,-3,s.Rational(2,3),s.Rational(-1,5))
    count=Counter()
    totals=Counter()
    examples=[]
    for i in range(n):
        if i%4==0:
            e=X.random_poly(rng,xs,rng.randint(1,12))
        elif i%4==1:
            req=xs[:rng.randint(2,5)]
            residual=[x for x in xs if x not in req]
            e=s.Add(*(X.random_poly(rng,req,rng.randint(2,5))*X.random_poly(rng,residual,1)
                      for _ in range(rng.randint(2,6))))
        elif i%4==2:
            e=(X.random_poly(rng,xs,3)+1)*X.random_poly(rng,xs,4)
        else:
            # Factored nested coefficient with potentially partial coverage.
            a,b,c,x,y,z=xs[:6]
            e=(a+1)*(b+c*(a+1))*(1+x*y)+z*(a+b)
        before=s.srepr(e)
        sessions=[Session(e,False),Session(e,True),Session(e,True,indexed=False)]
        names=['strict','relaxed','relaxed-scan']
        if handoff:
            sessions.append(Session(e,True,handoff=True))
            names.append('handoff')
        raw=[]
        for j in range(3):
            keys=rng.sample(xs,rng.randint(1,8))
            if j==2:
                keys=keys[:max(1,len(keys)//2)]
            raw.append({x:rng.choice(values) for x in keys})
            raw.append({x:rng.choice(values) for x in keys})
        raw.append(raw[0])
        for d in raw:
            clear_cache()
            want=e.subs(d)
            reverse=e.subs(list(reversed(tuple(d.items()))))
            strict_admitted=X.compiler(e,d.keys()) is not None
            for mode,ss in zip(names,sessions):
                prev=ss.stats['admitted']
                got=ss.run(d)
                admit=ss.stats['admitted']>prev
                partial=admit and not ss.plan.complete
                if mode=='strict':
                    assert admit==strict_admitted,(seed,i,e,d,admit,strict_admitted)
                if strict_admitted:
                    assert admit and not partial,(seed,i,e,d,mode)
                local=Counter()
                classify(got,want,partial,local,(seed,i,e,d,mode))
                count.update({(mode,k):v for k,v in local.items()})
                count[mode,'partial' if partial else 'strict admitted' if admit else 'fallback']+=1
                if admit:
                    # If complete, must match alternate ordered list
                    # structurally too, like F32x/Y. Partial only exact math.
                    assert (_aresame(got,reverse) if not partial else poly_equal(got,reverse)),(seed,i,e,d,mode,got,reverse)
                if local['equivalent different structure'] and len(examples)<8:
                    examples.append((str(e),str(d),str(want),str(got)))
            assert s.srepr(e)==before
        for mode,ss in zip(names,sessions):
            totals.update({(mode,k):v for k,v in ss.stats.items()})
    print('seed',seed,'counts',dict(count),'counters',dict(totals),flush=True)
    print('representative structural differences',examples,flush=True)


def audit():
    a,b,c,x,y,z=s.symbols('a b c x y z')
    e=(a+1)*(b+c*(a+1)); d={b:0,c:-1}
    want=e.subs(d)
    got=Session(e,True).run(d)
    assert not _aresame(got,want) and poly_equal(got,want)
    with distribute(False):
        assert _aresame(e.subs(d),e.xreplace(d))
    print('Number*Add issue:',e,d,'ordinary:',want,'relaxed:',got,
          'factor_terms:',s.factor_terms(got),flush=True)
    controls=[
        (e,d,{},True),(x*(b+c*(a+1)),d,{},True),
        (x+y,{x:0,y:0},{},False),(x*y+x*z,{y:1,z:-1},{},False),
        (x/y,{x:0,y:0},{},False),(s.sqrt(x)+y,{x:4,y:1},{},False),
        (s.Integral(x+y,(x,0,1)),{x:2,y:3},{},False),
        (s.Derivative(s.Function('f')(x),x)+y,{x:2,y:3},{},False),
        (s.Add(x,x,evaluate=False),{x:1,y:1},{},False),
        (s.Mul(y,x,evaluate=False),{x:1,y:1},{},False),
        (x+y,{x:1,y:2},{'simultaneous':True},False),
        (x+y,{x:s.oo,y:0},{},False),
        ((x-1)*y,[(x,1),(y,s.oo)],{},False),
        (x+y,{x:z,y:1},{},False),
        (x+y,[(x,1),(x,2),(y,1)],{},False),
        (s.Symbol('x',positive=True)+y,{x:1,y:2},{},False),
        (x+y,{a:1,b:2},{},False),(x+y,{x:2},{},False),
        (z*(a+b),{x:2,y:3},{},True),
        ((a+b)*(x+y),{x:0},{},True),
        (x+y,{}, {},False),
        (s.Mul(2,x+y,evaluate=False),{x:1,y:1},{},False),
    ]
    counts=Counter()
    for e,d,kw,partial in controls:
        for relax in (False,True):
            ss=Session(e,relax)
            want=e.subs(d,**kw)
            got=ss.run(d,**kw)
            classify(got,want,relax and partial and bool(ss.stats['partial calls']),counts,(e,d,kw,relax))
            if not partial and (kw or type(d) is not dict or X.rules(d) is None or Y.acquire(e,Counter()) is None):
                assert ss.stats['fallback']==1
    for relax in (False,True):
        e=x+y+z;d={x:1,y:2}
        ss=Session(e,relax)
        assert _aresame(ss.run(d),e.subs(d))
        with s.evaluate(False):
            assert _aresame(ss.run(d),e.subs(d));counts['control']+=1
        with distribute(False):
            assert _aresame(ss.run(d),e.subs(d));counts['control']+=1
        registry=Basic._constructor_postprocessor_mapping
        assert s.Symbol not in registry
        registry[s.Symbol]={'Add':[lambda a:a]}
        try:
            assert _aresame(ss.run(d),e.subs(d));counts['control']+=1
        finally:
            del registry[s.Symbol];clear_cache()
        ss._source=x+y+2*z
        assert _aresame(ss.run(d),ss.source.subs(d));counts['control']+=1
        assert ss.stats['fallback']==3 and ss.stats['bodies']==2
    print('audit',dict(counts),flush=True)


def workload(label):
    if label.startswith('reported/partial'):
        e,ds=X.reported_poly(False)
        keys=tuple(ds[0])
        rng=Random(3219)
        n=int(label.split('/')[-1])
        out=[]
        for j in range(n):
            subset=rng.sample(keys,42)
            out.append({k:s.Rational(rng.randint(-2,2),rng.randint(1,3)) for k in subset})
        return e,out
    if label=='partial/factored':
        a,b,c,x,y,z=s.symbols('a b c x y z')
        e=s.Add(*((z**i)*(a+1)*(b+c*(a+1))*(1+x*y) for i in range(1,21)))
        return e,[{b:s.Integer(i%3),c:s.Integer(-1),x:s.Rational(i,3)} for i in range(1,13)]
    return Y.workload(label)


def bench(reps,select,modes=('ordinary','xreplace','y-lazy','z-strict','z-poly')):
    labels=('onehot/24/all','reported/84/all','reported/mixed-keys','rational/84',
            'flat-changing/1000/12','flat-same/1000/12','flat-miss/1000/12',
            'partial-coeff/24','reported/partial/1','reported/partial/12','partial/factored')
    for label in labels:
        if select and label not in select:
            continue
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        # All workloads here are exact polynomial workloads. Count
        # structural differences for xreplace, not just "successful" ones.
        times=defaultdict(list); total=Counter(); differences=Counter()
        strict=[X.compiler(e,d.keys()) is not None for d in ds]
        for j in range(reps):
            shift=j%len(modes)
            for mode in modes[shift:]+modes[:shift]:
                clear_cache();e,ds=workload(label);clear_cache()
                st=Counter()
                start=perf_counter_ns()
                if mode=='ordinary':
                    got=[e.subs(d) for d in ds]
                elif mode=='xreplace':
                    got=[e.xreplace(d) for d in ds]
                elif mode=='y-lazy':
                    ss=Y.Session(e,'lazy',st);got=[ss.run(d) for d in ds]
                else:
                    ss=Session(e,mode in ('z-poly','z-handoff'),'lazy',st,handoff=mode=='z-handoff');got=[ss.run(d) for d in ds]
                times[mode].append((perf_counter_ns()-start)/1e6)
                for i,(a,b) in enumerate(zip(got,want)):
                    if not _aresame(a,b):
                        assert mode=='xreplace' or (mode in ('z-poly','z-handoff') and not strict[i]),(label,mode,i,a,b)
                        assert poly_equal(a,b),(label,mode,i,a,b)
                        differences[mode]+=1
                total.update({(mode,k):v for k,v in st.items()})
        print(label,len(ds),'ms',{m:round(median(times[m]),5) for m in modes},
              'structural differences',dict(differences),'stats',dict(total),flush=True)


def memory(reps):
    for label in ('reported/84/all','flat-changing/1000/12','reported/partial/1'):
        for mode in ('y-lazy','z-view'):
            rows=[]
            for _ in range(reps):
                clear_cache();e,ds=workload(label);clear_cache()
                vals=X.rules(ds[0]);gc.collect();st=Counter()
                tracemalloc.start()
                try:
                    b=Y.acquire(e,st)
                    assert b is not None
                    body_end=tracemalloc.get_traced_memory()[0]
                    if mode=='y-lazy':
                        p=Y.project(b,vals.keys(),None,st)
                    else:
                        p=view(b,vals.keys(),None,st,True)
                    end,peak=tracemalloc.get_traced_memory()
                    rows.append((body_end,end,peak,p is not None))
                finally:
                    tracemalloc.stop()
                    del b,p
            print(label,mode,'KiB body,body+plan,peak',
                  tuple(round(median(row[i] for row in rows)/1024,2) for i in range(3)),
                  'admitted',rows[0][3],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['verify','audit','bench','memory'])
    p.add_argument('--seed',type=int,default=3219)
    p.add_argument('--n',type=int,default=300)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--select',nargs='*',default=())
    p.add_argument('--handoff',action='store_true')
    p.add_argument('--modes',nargs='+',default=('ordinary','xreplace','y-lazy','z-strict','z-poly'))
    a=p.parse_args()
    print(s.__version__,sys.version.split()[0],flush=True)
    if a.command=='verify': verify(a.seed,a.n,a.handoff)
    elif a.command=='audit': audit()
    elif a.command=='memory': memory(a.reps)
    else: bench(a.reps,a.select,a.modes)
