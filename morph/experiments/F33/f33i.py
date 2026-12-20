"""F33i: sparse outer-factor edits from ordered source runs.
AI-assisted GPT-6.2. Research only; no production SymPy changes.
"""
from collections import Counter, defaultdict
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

import f32x as X
import f32y as Y
import f32z as Z
import f33b as B
import f33c as C
import f33d as D
import f33e as E
import f33f as F
import f33g as G
import f33h as H
from bisect import bisect_left
from sympy.core.basic import _cmp_name
from f33e import DeltaAdd, MISS

POLICIES = ('splice', 'seek', 'seek-memo', 'suffix')
from f33h import FlatKey, AddKey, AddTailKey


def base_name(entry):
    return entry[0].name


def factor_power(entry):
    return entry[1]


def seek_positions(factors, keys):
    """Exact lookup in two certified source runs, no new per-factor index.

    Y.acquire admits only default-assumption Symbol bases and integer
    powers of these bases. Under the H class-order guard, bare Symbols
    precede Pow. Within both runs Basic.compare orders by base name:
    all admitted Symbols have identical assumptions. Bases are distinct
    across the two runs. Verify equality of any found base.
    """
    n=len(factors)
    split=bisect_left(factors,2,key=factor_power)
    hits=[]
    for b in keys:
        i=bisect_left(factors,b.name,0,split,key=base_name)
        if i<split and factors[i][0]==b:
            hits.append(i)
            continue
        i=bisect_left(factors,b.name,split,n,key=base_name)
        if i<n and factors[i][0]==b:
            hits.append(i)
    hits.sort()
    return tuple(hits)


class Node(D.Node):
    """One demand-created sparse edit plan per current local view.

    Record only touched outer positions, not residual tuples or full
    base-to-position indexes. Invalidate when the local-key view changes.
    """
    def __init__(self, body, stats):
        super().__init__(body,stats,'meet')
        self.flat_edits=None

    def project(self, keys):
        old=self.keys
        result=super().project(keys)
        if self.keys is not old:
            if self.flat_edits is not None:
                self.stats['discarded outer plans']+=len(self.flat_edits)
                self.flat_edits=None
        return result

    def positions(self,i,term):
        st=self.stats
        if self.flat_edits is None:
            self.flat_edits={}
        if i in self.flat_edits:
            st['borrowed outer plans']+=1
            return self.flat_edits[i]
        positions=seek_positions(term.factors,self.keys)
        self.flat_edits[i]=positions
        st['outer plan builds']+=1
        st['outer plan positions']+=len(positions)
        st['outer seek probe bound']+=(2*len(self.keys)+1)*len(term.factors).bit_length()
        return positions


def sparse_outer(node,i,t,vals,policy,st):
    """Try cheap sparse selection, then copy source spans in C.

    Return None to request the original scan. Otherwise return exact
    coefficient, residual list and hit flag. A zero returns immediately
    (no need for any residual or child work).
    """
    width=len(t.factors)
    if not width:
        return None
    # Conservative bound on binary probes (two runs searched per key,
    # plus the run split). For dense/short products, retain the scan.
    bound=(2*len(node.keys)+1)*width.bit_length()
    if bound>=width:
        return None
    if policy=='seek-memo':
        edits=node.positions(i,t)
    else:
        edits=seek_positions(t.factors,node.keys)
        st['outer seek requests']+=1
        st['outer seek probe bound']+=bound
    st['sparse outer terms']+=1
    st['avoided linear factor probes bound']+=width
    v=t.coefficient
    for j in edits:
        b,p,_=t.factors[j]
        value=vals[b]
        if not value:
            st['zero short circuits']+=1
            return 0,[],True
        if value!=1:
            v*=value**p if p!=1 else value

    # Width sufficient for seeking implies a Mul source (admission).
    args=t.source.args
    first=int(type(args[0]) in X.R)
    stop=first+width
    if not edits:
        residual=list(args[first:stop])
        st['unchanged prefixes']+=1
    else:
        residual=[]
        pos=first
        for j in edits:
            end=first+j
            if pos<end:
                residual.extend(args[pos:end])
            pos=end+1
        if pos<stop:
            residual.extend(args[pos:stop])
    st['outer edited factors']+=len(edits)
    st['copied flat references']+=len(residual)
    return v,residual,bool(edits)


def signature(key,st):
    """Same F33f coarse signature; copy certified prefix references as slices."""
    typ=type(key)
    if typ is FlatKey:
        st['flat signature skips']+=1
        return None,False
    if typ is AddKey:
        st['borrowed signature prefix factors']+=len(key)-1
        a=key[-1]
        return key[:-1]+(F.shape(a),),isinstance(a,DeltaAdd)
    if typ is AddTailKey:
        start=H.tail_start(key)
        suffix=key[start:]
        st['borrowed signature prefix factors']+=start
        return (key[:start]+tuple(F.shape(a) for a in suffix),
                any(isinstance(a,DeltaAdd) for a in suffix))
    has_delta=any(isinstance(a,DeltaAdd) for a in key)
    if not has_delta and not any(type(a) is s.Add for a in key):
        return None,False
    return F.skeleton(key),has_delta


def pending_count(key):
    typ=type(key)
    if typ is FlatKey:
        return 0
    if typ is AddKey:
        return int(isinstance(key[-1],DeltaAdd))
    if typ is AddTailKey:
        key=key[H.tail_start(key):]
    return sum(isinstance(a,E.PENDING) for a in key)


class SuffixCompare(F.Compare):
    """Identify the same shape buckets without re-scanning flat factors.

    Use exactly the F33f signature spelling; a tagged and untagged
    key may still share a bucket. All exact source-difference proofs,
    blocking, merge order and representative preference are unchanged.
    """
    def coalesce(self,d):
        if len(d)<2:
            return
        st=self.st
        reps={}
        for k in tuple(d):
            sig,has_delta=signature(k,st)
            if sig is None:
                continue
            other=reps.get(sig)
            if other is None:
                reps[sig]=(k,has_delta)
                continue
            if other is MISS:
                st['skipped shape requests']+=1
                continue
            other,other_delta=other
            if not (has_delta or other_delta):
                continue
            if not self.equal_key(k,other):
                st['blocked shape groups']+=1
                reps[sig]=MISS
                continue
            st['native key merges']+=1
            value=d.pop(k)+d.pop(other)
            if not value:
                reps.pop(sig)
                st['native key cancellations']+=1
                continue
            if pending_count(other)<=pending_count(k):
                chosen,delta=other,other_delta
            else:
                chosen,delta=k,has_delta
            d[chosen]=value
            reps[sig]=(chosen,delta)


class Session(D.Session):
    def __init__(self, source, policy, stats=None):
        assert policy in POLICIES
        self.publication_policy = 'tail'
        self.outer_policy = policy
        super().__init__(source, 'meet', stats)
        self.lazy = self.relay = True
        self.certificates = {}
        self.slices = True
        self.stable = set()

    def new_node(self, body):
        self.stable.add(id(body.source))
        if self.outer_policy=='seek-memo':
            return Node(body,self.stats)
        return super().new_node(body)

    def run(self, mapping, **kwargs):
        st = self.stats
        if kwargs or not X.safe():
            st['fallback'] += 1
            return self.source.subs(mapping, **kwargs)
        vals = X.rules(mapping)
        if not vals:
            st['fallback'] += 1
            return self.source.subs(mapping)
        if not self.attempted:
            self.body = Y.acquire(self.source, st)
            self.attempted = True
            if self.body is not None:
                self.root = self.new_node(self.body)
        if self.body is None:
            st['fallback'] += 1
            return self.source.subs(mapping)
        keys = frozenset(vals)
        # Complete-coverage cases use the original strict implementation
        # unchanged across experimental modes.
        if self.body.required.issubset(keys):
            st['strict'] += 1
            affected = self.root.project(keys)
            return Z.publish_full(self.body, Z.View(keys, affected, True), vals, st)
        # The acquisition proof is about canonical source order. The
        # admitted classes must still have the class-order relation used
        # by the flat-prefix (+ one Add tail) representation.
        if not (_cmp_name(s.Symbol,s.Pow)<0 and _cmp_name(s.Pow,s.Add)<0):
            st['fallback']+=1
            return self.source.subs(mapping)
        st['partial'] += 1
        memo = {}
        outer_policy=self.outer_policy
        proof_cls=SuffixCompare if outer_policy=='suffix' else F.Compare
        proof=proof_cls(st,self.certificates,self.stable,self.slices)

        def term(node,i,t):
            native=False
            selected=(sparse_outer(node,i,t,vals,outer_policy,st)
                      if outer_policy!='splice' else None)
            if selected is not None:
                v,residual,hit=selected
                if not v:
                    return 0,(),True,native
            else:
                v=t.coefficient
                residual=[]
                hit=False
                for b,p,a in t.factors:
                    n=vals.get(b,MISS)
                    if n is MISS:
                        residual.append(a)
                    else:
                        hit=True
                        if not n:
                            st['zero short circuits']+=1
                            return 0,(),True,native
                        if n!=1:
                            v*=n**p if p!=1 else n
            if not t.sums:
                return v, FlatKey(residual), hit, native
            inherited=True
            adds=0
            # Admission + H class-order guard already established the
            # source Add suffix. Do not rediscover it by scanning args.
            sources=t.source.args[-len(t.sums):]
            st['borrowed source Add tails']+=len(sources)
            st['avoided source factor type visits']+=len(t.factors)
            for child,source in zip(t.sums,sources,strict=True):
                ident = id(child)
                if ident not in memo:
                    memo[ident] = sum_node(self.node(child, source), True)
                else:
                    st['borrowed child results'] += 1
                n, child_hit = memo[ident]
                hit |= child_hit
                if isinstance(n, Z.Contribution):
                    if not n.coefficient:
                        st['zero short circuits'] += 1
                        return 0, (), True, native
                    v *= n.coefficient
                    if n.factors:
                        inherited=False
                        residual.extend(n.factors)
                elif type(n) in X.R:
                    k = X.number(n)
                    if not k:
                        st['zero short circuits'] += 1
                        return 0, (), True, native
                    v *= k
                else:
                    if isinstance(n, E.PENDING):
                        native = True
                        st['provisional factor handoffs'] += 1
                    residual.append(n)
                    if type(n) is s.Add or isinstance(n,DeltaAdd):
                        adds+=1
                    else:
                        inherited=False
            if inherited:
                if adds==0:
                    return v, FlatKey(residual), hit, native
                if adds==1:
                    return v, AddKey(residual), hit, native
                if self.publication_policy=='tail':
                    return v, AddTailKey(residual), hit, native
            return v, tuple(residual), hit, native

        def sum_node(node, nested):
            positions = node.project(keys)
            if not positions:
                st['node misses'] += 1
                return node.body.source, False
            d = {}
            changed = set()
            native = False
            for i in sorted(positions):
                st['term visits'] += 1
                v, key, hit, handed = term(node,i,node.body.terms[i])
                native |= handed
                if hit:
                    changed.add(i)
                    Z.add_contribution(d, v, key, st)
            if not changed:
                return node.body.source, False
            if nested:
                st['nested changes'] += 1
            if native:
                proof.coalesce(d)
                if self.relay and nested and (
                        any(pending_count(key) for key in d) if outer_policy=='suffix'
                        else any(isinstance(a,E.PENDING) for key in d for a in key)):
                    st['pending merges'] += 1
                    return H.PendingMerge(node, changed, d, self.publication_policy), True
                d = H.resolve(d.items(), st)
            return H.merge_delta(node, changed, d, nested, self.lazy, self.publication_policy), True

        result = sum_node(self.root, False)[0]
        if self.lazy:
            for n, _ in memo.values():
                if isinstance(n, DeltaAdd) and n.expr is None:
                    st['unmaterialized child deltas'] += 1
                    st['avoided retained terms'] += n.live
                    st['avoided incoming terms'] += len(n.incoming)
                elif isinstance(n, E.PendingMerge) and n.result is MISS:
                    st['unresolved pending merges'] += 1
        return result

def make_session(e,policy):
    if policy in ('d','e','memo','emit','merge','sparse','carry','all','tail'):
        return H.make_session(e,policy)
    return Session(e,policy)

def workload(label):
    if label.startswith(('factor-edit/','factor-changing/','factor-dense/')):
        kind,width,terms,count=label.split('/')
        n,t,c=map(int,(width,terms,count))
        a,v=s.symbols('a v')
        xs=s.symbols('x:'+str(n))
        ys=s.symbols('y:'+str(t))
        zs=s.symbols('z:'+str(t))
        flat=s.Mul(*(x if i%2 else x**2 for i,x in enumerate(xs)))
        e=s.Add(*(flat*ys[i]*(2+zs[i]+a*ys[i]) for i in range(t)))+v
        ds=[]
        for j in range(c):
            d={a:s.Integer(j%3-1)}
            if kind=='factor-dense':
                d.update((x,s.Integer(1+j%2)) for x in xs)
            elif kind=='factor-edit':
                d[xs[n//2]]=s.Integer(1+j%3)
            else:
                d[xs[j%n]]=s.Integer(1+j%3)
            ds.append(d)
        return e,ds
    return H.workload(label)

def check(e, ds, counts, policies=POLICIES):
    original=s.srepr(e)
    ref=H.Session(e,'tail')
    sessions=[(p,Session(e,p)) for p in policies]
    for d in ds:
        clear_cache()
        want=e.subs(d)
        target=ref.run(d)
        for p,ss in sessions:
            before=ss.stats['partial']
            got=ss.run(d)
            partial=ss.stats['partial']!=before
            assert _aresame(got,target),(p,e,d,got,target)
            counts[p,'H structural']+=1
            if _aresame(got,want):
                counts[p,'subs structural']+=1
            else:
                assert partial and Z.poly_equal(got,want),(p,e,d,got,want)
                counts[p,'subs exactly equivalent']+=1
        assert s.srepr(e)==original
    for p,ss in sessions:
        counts.update({(p,k):v for k,v in ss.stats.items()})


def audit():
    a,b,c,x,y,z,u,v,w=s.symbols('a b c x y z u v w')
    # All-survive, retained collision, repeated base, single Add
    # distribution, collapsed scalar and singleton, and reordered keys.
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
    ]
    ds=[{a:i,b:j} for i in (0,1,-1,s.Rational(2,3))
                  for j in (0,1,-1,s.Rational(-1,2))]
    ds += [{a:0,b:0,u:0},{a:0,b:0,x:0},{a:2,b:2,x:1},
           {a:1,b:1,u:-2},{a:0,b:0,y:0},{a:0,b:0,c:0}]
    counts=Counter()
    for expr in cases:
        check(expr,ds,counts)
    # Force sparse posting proof with collision/cancellation.
    retained=s.Add(*(s.Symbol('r'+str(i))*x for i in range(100)))
    expr=u*(a*x+y+2)-u*(x+y+2)+retained+3
    check(expr,[{a:1},{a:2},{a:0},{a:-1}],counts)
    assert counts['seek','boundary posting publications']
    assert counts['seek','retained exact cancellations']
    # Seek oracle on varied mixed Symbol/Pow runs, including absent
    # names, empty runs, dense hits and nonnumeric lexical ordering.
    rng=Random(399)
    xs=s.symbols('p:128')
    miss=s.symbols('q:8')
    trials=Counter()
    for j in range(1000):
        bases=rng.sample(xs,rng.randint(2,len(xs)))
        factors=s.Mul(*(x**(1 if j%3==0 else 2 if j%3==1
                           else rng.randint(1,5)) for x in bases))
        acquired=Y.acquire(factors,Counter())
        term=acquired.terms[0]
        keys=frozenset(rng.sample(xs+miss,rng.randint(0,len(xs)+len(miss))))
        got=seek_positions(term.factors,keys)
        want=tuple(i for i,(b,_,_) in enumerate(term.factors) if b in keys)
        assert got==want,(factors,keys,got,want)
        trials['exact seek checks']+=1
        trials['found positions']+=len(got)
        # Build exact tagged ordinary keys from the admitted runs.
        raw=tuple(x[2] for x in term.factors)
        suffix=(2+x+y,3+z+w)
        for key in (FlatKey(raw),AddKey((*raw,suffix[0])),
                    AddTailKey((*raw,*suffix))):
            sig,has=signature(key,Counter())
            assert not has and pending_count(key)==0
            assert sig is None if type(key) is FlatKey else sig==F.skeleton(key)
            trials['signature matches']+=1
    for label in ('factor-width/64/3/12','factor-edit/64/3/12',
                  'factor-changing/64/3/12','factor-dense/32/3/6'):
        e,ds=workload(label)
        check(e,ds,counts)
        # Repeated zero edits and irrelevant-key changes must be handled
        # independently from retained positional plans.
        if label.startswith('factor-edit'):
            d=dict(ds[0])
            key=next(k for k in d if k.name!='a')
            check(e,[d,dict(d),{**d,key:0},{**d,key:2},
                     {**d,s.Symbol('unrelated'):1}],counts)
    assert counts['seek','outer seek requests']
    assert counts['seek-memo','borrowed outer plans']
    assert counts['seek-memo','discarded outer plans']
    assert counts['suffix','borrowed signature prefix factors']
    # Unsupported mappings, unevaluated state and callbacks are still
    # delegated by the unchanged F33f admission gate.
    for mode in POLICIES:
        e=(a+x+y)*z+u
        ss=Session(e,mode)
        for mapping,kwargs in [({a:1},{'simultaneous':True}),({a:1.5},{}),
                               ({a:x},{}),({x+y:1},{}),({}, {})]:
            before=ss.stats['fallback']
            assert _aresame(ss.run(mapping,**kwargs),e.subs(mapping,**kwargs))
            assert ss.stats['fallback']==before+1
        with s.evaluate(False):
            assert _aresame(ss.run({a:1}),e.subs({a:1}))
        with distribute(False):
            assert _aresame(ss.run({a:1}),e.subs({a:1}))
        registry=Basic._constructor_postprocessor_mapping
        assert s.Symbol not in registry
        registry[s.Symbol]={'Add':[lambda a:a]}
        try:
            assert _aresame(ss.run({a:1}),e.subs({a:1}))
        finally:
            del registry[s.Symbol]
            clear_cache()
        assert ss.stats['fallback']==8
        for expr in (x/y, s.sqrt(x)+y, s.Add(x,x,evaluate=False),
                     s.Integral(x+y,(x,0,1))):
            other=Session(expr,mode)
            assert _aresame(other.run({x:2}),expr.subs({x:2}))
            assert other.stats['fallback']==1
    print('seek oracle',dict(trials))
    print('audit',dict(counts),flush=True)


def verify(seed,n):
    rng=Random(seed)
    xs=s.symbols('x:12')
    vs=[0,1,-1,2,-2,s.Rational(1,3),s.Rational(-2,3)]
    st=Counter()
    for j in range(n):
        k=j%15
        if k==0:
            e=X.random_poly(rng,xs,rng.randint(2,12))
        elif k==1:
            a,z=xs[:2]
            e=z*s.Add(*(rng.choice(vs)*x+rng.choice(vs)*a*x for x in xs[2:]))
        elif k==2:
            req,res=xs[:4],xs[4:]
            e=s.Add(*(X.random_poly(rng,req,4)*X.random_poly(rng,res,1) for _ in range(4)))
        elif k==3:
            a,b,c,u,v,w,x,y,z,t=xs[:10]
            e=(a+1)*(b+c*(a+1))*(1+u*v)+w*(a+b)+z*(x+y)
        elif k==4:
            poly=X.random_poly(rng,xs[:5],4)+1
            e=X.random_poly(rng,xs[5:],3)*poly+xs[0]*poly
        else:
            a,b,c,d,u,v=xs[:6]
            p=X.random_poly(rng,xs[6:],rng.randint(2,6))+3
            if k==5:
                child=p+a*xs[6]
                e=u*b*child+u*c*child+v
            elif k==6:
                e=u*(p+a*xs[6])-u*(p+b*xs[6])+v
            elif k==7:
                e=u*(p+a*xs[6])*(b+c)+v
            elif k==8:
                mid=u*(p+a*xs[6])+v
                e=b*d*mid+c*d*mid+xs[-1]
            elif k==9:
                mid=u*(p+a*xs[6])-u*(p+b*xs[6])+v
                e=d*mid+xs[-1]
            elif k==10:
                mid=u*(p+a*xs[6])+v
                e=d*(mid*(b+c)+xs[6])+xs[-1]
            elif k==11:
                e=u*(p+a*xs[6])-u*p+v
            elif k==12:
                e=u*b*p-u*c*(p+a*xs[6])+v
            elif k==13:
                e=u*(p+a*xs[6])+u*(p+b*xs[6])+v
            else:
                q=X.random_poly(rng,xs[6:],rng.randint(2,6))+3
                e=u*(p+a*xs[6])-u*(q+b*xs[6])+v
        ds=[]
        if k>=5:
            a,b,c,d,u,v=xs[:6]
            ds += [{a:1,b:1,c:-1},{a:-1,b:-1,c:1},{a:0,b:0,c:0},
                   {a:0,b:1,c:1},{a:2,b:2,c:2}]
        for _ in range(3):
            keys=rng.sample(xs,rng.randint(1,len(xs)))
            ds.extend({x:rng.choice(vs) for x in keys} for _ in range(2))
        ds.append(ds[0])
        check(e,ds,st)
    print('verify',seed,n,dict(st),flush=True)


def verify_wide(seed,n):
    """Vary exact outer keys, powers, child collapse and zero across views."""
    rng=Random(seed)
    xs=s.symbols('x:96')
    a,b,c,u,v,w,y,z=s.symbols('a b c u v w y z')
    vs=(0,1,-1,2,s.Rational(2,3),s.Rational(-1,2))
    counts=Counter()
    for j in range(n):
        width=rng.choice((24,32,48,64,96))
        bases=rng.sample(xs,width)
        prefix=s.Mul(*(x**rng.randint(1,4) for x in bases))
        left=a*y+z+(1 if j%3 else 0)
        right=b*y+w+2
        if j%4==0:
            expr=prefix*u*left*right+v
        elif j%4==1:
            # Two changed parent terms, possible exact key collision.
            expr=prefix*u*(a*y+z+1)-prefix*u*(b*y+z+1)+v
        elif j%4==2:
            expr=prefix*left*right+u*(a*y+w)+v
        else:
            expr=prefix*u*left+prefix*v*right+w
        first,second=rng.sample(bases,2)
        d={a:rng.choice(vs),b:rng.choice(vs),first:rng.choice(vs)}
        ds=[d,{**d,first:0},{**d,first:s.Rational(2,3)},
            {a:1,b:1,second:-2},{**d,s.Symbol('absent'):1},
            {a:0,b:0,y:0},d]
        if j%8==0:
            ds.append({a:1,**{t:rng.choice(vs[1:]) for t in bases[:width//2]}})
        check(expr,ds,counts)
    print('wide verify',seed,n,dict(counts),flush=True)


def profile(label,modes):
    import cProfile
    import pstats
    e,ds=workload(label)
    for mode in modes:
        ss=make_session(e,mode)
        ss.run(ds[0])
        ss.stats.clear()
        clear_cache()
        prof=cProfile.Profile()
        prof.enable()
        for d in ds:
            ss.run(d)
        prof.disable()
        print('\nPOLICY',mode,'stats',dict(ss.stats),flush=True)
        for order in ('cumulative','time'):
            pstats.Stats(prof).strip_dirs().sort_stats(order).print_stats(35)


def bench(reps,labels,modes,warm):
    for label in labels:
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        ref=H.Session(e,'tail')
        targets=[ref.run(d) for d in ds]
        times=defaultdict(list);counts={};differences=Counter()
        for j in range(reps):
            for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
                clear_cache()
                ss=make_session(e,mode) if mode not in ('ordinary','xreplace') else None
                if warm and ss is not None:
                    ss.run(ds[0]);ss.stats.clear()
                clear_cache()
                start=perf_counter_ns()
                if mode=='ordinary':
                    got=[e.subs(d) for d in ds]
                elif mode=='xreplace':
                    got=[e.xreplace(d) for d in ds]
                else:
                    got=[ss.run(d) for d in ds]
                times[mode].append((perf_counter_ns()-start)/1e6)
                for a,b,t in zip(got,want,targets):
                    if mode in POLICIES or mode in ('d','e','memo','emit','merge','sparse','carry','all','tail'):
                        assert _aresame(a,t), (label,mode,a,t)
                    if not _aresame(a,b):
                        assert Z.poly_equal(a,b),(label,mode,a,b)
                        differences[mode]+=1
                counts[mode]=dict(ss.stats) if ss is not None else {}
        print(label,'retained' if warm else 'cold',
              {k:round(median(v),4) for k,v in times.items()},
              'diffs',dict(differences),'counts',counts,flush=True)


def memory(labels,modes,reps):
    # Same prebuilt source; measure incremental allocations retained by
    # body/session plus other allocations after clearing caches and GC.
    for label in labels:
        e,ds=workload(label)
        for mode in modes:
            if mode in ('ordinary','xreplace'): continue
            rows=[]
            for _ in range(reps):
                clear_cache();gc.collect()
                tracemalloc.start()
                ss=make_session(e,mode)
                for d in ds: ss.run(d)
                clear_cache();gc.collect()
                end,peak=tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rows.append((end,peak))
                del ss
            print(label,mode,'KiB retained/peak',
                  [round(median(row[i] for row in rows)/1024,2) for i in range(2)],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('audit','verify','wide','bench','memory','profile'))
    p.add_argument('--seed',type=int,default=3361)
    p.add_argument('--n',type=int,default=400)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('tail',)+POLICIES)
    p.add_argument('--select',nargs='+',default=['reported/partial/12','tiny/60/2/12','tiny/60/6/12',
        'nested/500/12','cancel/500/12','relay-deep/500/12',
        'pair/500/12','pair-mixed/500/12','pair-different/500/12',
        'pair-cross/500/12','pair-survive/500/12','retain-sparse/500/12','pair-ordinary/500/12',
        'shape-collision/60/12','independent/40/6','retained-equal/40/6'])
    args=p.parse_args()
    print(sys.version,s.__version__,s.__file__,flush=True)
    if args.command=='audit':audit()
    elif args.command=='verify':verify(args.seed,args.n)
    elif args.command=='wide':verify_wide(args.seed,args.n)
    elif args.command=='memory':memory(args.select,args.modes,args.reps)
    elif args.command=='profile':profile(args.select[0],args.modes)
    else:bench(args.reps,args.select,tuple(args.modes),args.warm)
