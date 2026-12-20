"""F33l: demand-created, term-local prefix retention across maps.
AI-assisted GPT-6.2. Research only, no production SymPy changes.
"""
from collections import Counter, defaultdict
from random import Random
from statistics import median
from time import perf_counter_ns
from itertools import chain
from typing import NamedTuple
import argparse
import gc
import sys
import tracemalloc

import sympy as s
from sympy.core.basic import Basic, _aresame, _cmp_name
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
import f33i as I
import f33j as J
from f33h import FlatKey, AddKey, AddTailKey
from f33e import DeltaAdd, MISS

import f33k as K

CORE_POLICIES = ('transient', 'retain', 'repeat')
POLICIES = CORE_POLICIES+('adaptive',)
WIDTH = K.WIDTH
SplitKey = K.SplitKey
collect = K.collect
pending_count = K.pending_count
PendingMerge = K.PendingMerge
merge_delta = K.merge_delta
resolve = K.resolve
SuffixCompare = K.SuffixCompare


def sparse_prefix(node,i,t,vals,st,keep):
    """Exact sparse edits + coefficient, optionally borrow a retained prefix.

    Return None for dense selections. Only called for wide source terms
    with Add children. Cache entries are term-local, and exact deletion
    positions (not the global or local key set) certify the residual.
    No value or child result is retained.
    """
    width=len(t.factors)
    bound=(2*len(node.keys)+1)*width.bit_length()
    if bound>=width:
        return None
    edits=I.seek_positions(t.factors,node.keys)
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
            return 0,[],True,edits,None,False
        if value!=1:
            v*=value**p if p!=1 else value
    plans=getattr(node,'prefixes',None) if keep else None
    previous=plans.get(i) if plans is not None else None
    same=previous is not None and previous[0]==edits
    prefix=previous[1] if same else None
    st['outer edited factors']+=len(edits)
    if prefix is not None:
        # Keep residual additions apart until final inherited certificate
        # is known. A shape loss restores the ordinary full residual.
        st['retained prefix borrows']+=1
        st['retained prefix factors borrowed']+=len(prefix.items)
        st['retained prefix source copies avoided']+=len(prefix.items)
        return v,[],bool(edits),edits,prefix,True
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
    st['copied flat references']+=len(residual)
    return v,residual,bool(edits),edits,None,same


def remember_prefix(node,i,edits,prefix,same,repeat,st):
    """One entry per actually consumed wide source term, no global table.

    Repeat stores only edit positions on first demand; retain stores the
    immutable prefix immediately. A changed signature replaces the entry
    only on successful certified demand. Slots do not grow across views.
    """
    plans=getattr(node,'prefixes',None)
    if plans is None:
        plans=node.prefixes={}
    if not same and i in plans:
        st['prefix entry replacements']+=1
    if repeat and not same:
        plans[i]=(edits,None)
        st['prefix demand markers']+=1
    else:
        plans[i]=(edits,prefix)
        st['prefix retentions']+=1
        st['prefix factors retained cumulatively']+=len(prefix.items)


def inherited_key(node,i,residual,adds,hit,edits,prefix,same,repeat,keep,st):
    cls=AddKey if adds==1 else AddTailKey
    if prefix is not None:
        if len(prefix.items)+len(residual)>=WIDTH:
            st['retained prefix hash factors avoided']+=len(prefix.items)
            return SplitKey(prefix,tuple(residual),cls,st)
        return cls(chain(prefix.items,residual))
    key=K.tagged(cls,residual,st)
    if keep and hit and edits is not None and type(key) is SplitKey:
        remember_prefix(node,i,edits,key.prefix,same,repeat,st)
    return key


class Session(K.Session):
    def __init__(self,source,policy,stats=None):
        assert policy in CORE_POLICIES
        super().__init__(source,'split-prefix',stats)
        self.repeat=policy=='repeat'
        self.keep=policy!='transient'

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
        shared,compared=self.shared,self.compared
        repeat,keep=self.repeat,self.keep
        proof=SuffixCompare(st,self.certificates,self.stable,self.slices,shared)

        def term(node,i,t):
            native=False
            prefix=None
            edits=None
            same=False
            planned=(sparse_prefix(node,i,t,vals,st,keep)
                     if len(t.factors)>=WIDTH-1 and t.sums else None)
            if planned is not None:
                v,residual,hit,edits,prefix,same=planned
                if not v:
                    return 0,(),True,native
            elif (selected:=I.sparse_outer(node,i,t,vals,'suffix',st)) is not None:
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
                if adds:
                    if edits is None:
                        return v,K.tagged(AddKey if adds==1 else AddTailKey,residual,st),hit,native
                    key=inherited_key(node,i,residual,adds,hit,edits,prefix,same,repeat,keep,st)
                    return v,key,hit,native
                if prefix is not None:
                    st['retained prefix flattened']+=1
                    return v, FlatKey(chain(prefix.items,residual)), hit, native
                return v, FlatKey(residual), hit, native
            if prefix is not None:
                st['retained prefix flattened']+=1
                return v, prefix.items+tuple(residual), hit, native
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
                    collect(d,v,key,st)
            if not changed:
                return node.body.source, False
            if nested:
                st['nested changes'] += 1
            if native:
                proof.coalesce(d)
                if self.relay and nested and any(pending_count(key) for key in d):
                    st['pending merges'] += 1
                    return PendingMerge(node, changed, d, shared,compared), True
                d = resolve(d.items(), st,shared)
            return merge_delta(node, changed, d, nested, self.lazy, shared, compared), True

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

class Adaptive(Session):
    """Stay in the real K path until a map exhibits actual wide demand.

    A map that both seeks sparse outer positions and establishes split
    prefixes permits the repeat policy from the next map. This is a
    performance heuristic, not a mathematical certificate. Individual
    entries still require the same exact positions and inherited split
    certificate. No traversal or new per-term work on non-promoted maps.
    """
    def __init__(self,source):
        super().__init__(source,'repeat')
        self.promoted=False

    def run(self,mapping,**kwargs):
        if self.promoted:
            return super().run(mapping,**kwargs)
        st=self.stats
        hashes=st['prefix hashes established']
        seeks=st['sparse outer terms']
        got=K.Session.run(self,mapping,**kwargs)
        if st['prefix hashes established']>hashes and st['sparse outer terms']>seeks:
            self.promoted=True
            st['adaptive promotions']+=1
        return got


def make_session(e,policy):
    if policy=='adaptive':
        return Adaptive(e)
    if policy not in POLICIES:
        return K.make_session(e,policy)
    return Session(e,policy)


def workload(label):
    if label.startswith(('factor-alternate/','factor-mixed/')):
        kind,width,terms,count=label.split('/')
        n,t,c=map(int,(width,terms,count))
        a,v=s.symbols('a v')
        xs=s.symbols('x:'+str(2*n))
        ys=s.symbols('y:'+str(t))
        zs=s.symbols('z:'+str(t))
        rng=Random(3412)
        products=[]
        for i in range(t):
            bases=xs[:n] if kind=='factor-alternate' else rng.sample(xs,n)
            flat=s.Mul(*(x if j%2 else x**2 for j,x in enumerate(bases)))
            products.append(flat*ys[i]*(2+zs[i]+a*ys[i]))
        e=s.Add(*products)+v
        ds=[{a:s.Integer(j%3-1),
             xs[j%2 if kind=='factor-alternate' else j%(2*n)]:s.Integer(1+j%3)}
            for j in range(c)]
        return e,ds
    return K.workload(label)


def check(e, ds, counts, policies=POLICIES):
    original=s.srepr(e)
    ref=K.Session(e,'split-prefix')
    sessions=[(p,make_session(e,p)) for p in policies]
    for d in ds:
        clear_cache()
        want=e.subs(d)
        target=ref.run(d)
        for p,ss in sessions:
            before=ss.stats['partial']
            got=ss.run(d)
            partial=ss.stats['partial']!=before
            assert _aresame(got,target),(p,e,d,got,target)
            counts[p,'K structural']+=1
            if ss.stats['native split keys']:
                assert all(type(a.args) is tuple or type(a.args) in (FlatKey,AddKey,AddTailKey)
                           for a in s.preorder_traversal(got)
                           if isinstance(a,Basic))
            if _aresame(got,want):
                counts[p,'subs structural']+=1
            else:
                assert partial and Z.poly_equal(got,want),(p,e,d,got,want)
                counts[p,'subs exactly equivalent']+=1
        assert s.srepr(e)==original
    for p,ss in sessions:
        counts.update({(p,k):v for k,v in ss.stats.items()})


def temporal_oracle():
    a,b,x,y,z,u,v=s.symbols('a b x y z u v')
    xs=s.symbols('p:72')
    flat=s.Mul(*(t if i%2 else t**2 for i,t in enumerate(xs)))
    e=flat*(a*x+y+z)*(b*x+y+2)+u
    ds=[{a:1},{a:2},{b:1},                  # same outer edits, different local keys
        {a:0,y:0,z:0},                     # child zero
        {a:0,y:0},                         # singleton; prefix must be flattened
        {a:1,x:0},                         # changed child shape
        {a:1,xs[0]:0},                     # outer zero before lookup
        {a:1,xs[0]:1},{b:1,xs[0]:2},       # different exact edit, then repeat
        {a:2,xs[1]:2},{b:2,xs[1]:2},       # replacement
        {a:1,xs[0]:3},{a:1,xs[0]:3},       # revisit old edit
        {a:1,**dict.fromkeys(xs[:40],1)},   # dense decline
        {a:2,xs[0]:1},{a:3,xs[0]:1},       # sparse after dense
        dict.fromkeys(e.free_symbols,1),   # strict complete coverage
        {a:1,xs[0]:1}]
    trials=Counter()
    for mode in POLICIES:
        ss=make_session(e,mode)
        ref=K.Session(e,'split-prefix')
        for j,d in enumerate(ds):
            got=ss.run(d)
            assert _aresame(got,ref.run(d)) and _aresame(got,e.subs(d)),(mode,d)
            for node in (ss.root,*ss.nodes.values()):
                plans=getattr(node,'prefixes',{})
                assert len(plans)<=len(node.body.terms)
                for i,(edits,prefix) in plans.items():
                    term=node.body.terms[i]
                    assert tuple(sorted(set(edits)))==edits
                    if prefix is not None:
                        exact=tuple(row[2] for k,row in enumerate(term.factors)
                                    if k not in edits)
                        assert prefix.items==exact and prefix.digest==hash(exact)
                        trials[mode,'exact retained prefixes']+=1
            if j==0:
                if mode in ('transient','adaptive'):
                    assert not hasattr(ss.root,'prefixes')
                else:
                    assert ss.root.prefixes
                    assert all((p is None)==(mode=='repeat')
                               for _,p in ss.root.prefixes.values())
            if j==1 and mode=='repeat' or j==2 and mode=='adaptive':
                assert all(p is not None for _,p in ss.root.prefixes.values())
            if j==1 and mode=='adaptive':
                assert ss.promoted and all(p is None for _,p in ss.root.prefixes.values())
        if mode!='transient':
            assert ss.stats['retained prefix borrows']
            assert ss.stats['prefix entry replacements']
            assert ss.stats['retained prefix flattened']
        else:
            assert not hasattr(ss.root,'prefixes')
        narrow=make_session((a*x+y+z)*(b*x+y+2)+u,mode)
        for d in ds[:4]: narrow.run(d)
        assert all(not hasattr(node,'prefixes') for node in
                   (narrow.root,*narrow.nodes.values()))
        # Alternating edits: second-demand policy must never keep tuples.
        rotate=make_session(e,mode)
        for j in range(8):
            rotate.run({a:1,xs[j%2]:1})
        if mode in ('repeat','adaptive'):
            assert all(p is None for _,p in rotate.root.prefixes.values())
        if mode=='adaptive':
            assert not narrow.promoted and ss.stats['adaptive promotions']==1
        trials[mode,'temporal maps']+=len(ds)
    print('temporal oracle',dict(trials),flush=True)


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
    assert counts['retain','boundary posting publications']
    assert counts['retain','retained exact cancellations']
    for label in ('factor-width/64/3/12','factor-tail/64/3/12',
                  'factor-edit/64/3/12','factor-changing/64/3/12',
                  'factor-early/64/3/12','factor-diverse/64/3/12',
                  'factor-dense/32/3/6'):
        e,ds=workload(label)
        check(e,ds,counts)
    p=s.Mul(*s.symbols('p:64'))
    e=p*u*(a*x+y+2)-p*u*(x+y+2)+p*v*(a*x+y+2)*(b*x+z+3)+w
    ds=[{a:1,b:1},{a:0,b:1},{a:2,b:0},{a:-1,b:-1}]
    check(e,ds,counts)
    e=p*u*(a*x+y+2)+p*v*(b*x+z+3)+retained
    check(e,[{a:1,b:1},{a:0,b:0},{a:-1,b:2}],counts)
    # The exact K key oracle remains unchanged in the separate baseline audit.
    assert counts['retain','retained prefix borrows']
    assert counts['repeat','retained prefix borrows']
    assert counts['adaptive','retained prefix borrows']
    temporal_oracle()
    # Unsupported mappings, unevaluated state and callbacks are still
    # delegated by the unchanged F33f admission gate.
    for mode in POLICIES:
        e=(a+x+y)*z+u
        ss=make_session(e,mode)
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
            other=make_session(expr,mode)
            assert _aresame(other.run({x:2}),expr.subs({x:2}))
            assert other.stats['fallback']==1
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
        ref=K.Session(e,'split-prefix')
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
                    if mode in POLICIES or mode in ('d','e','memo','emit','merge','sparse','carry','all','tail','suffix','hash','both','prefix','split','split-prefix','split-fresh'):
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
                slots=[entry for node in (ss.root,*ss.nodes.values())
                       for entry in getattr(node,'prefixes',{}).values()]
                census=(len(slots),sum(p is not None for _,p in slots),
                        sum(len(p.items) for _,p in slots if p is not None))
                del slots,ss
            print(label,mode,'KiB retained/peak',
                  [round(median(row[i] for row in rows)/1024,2) for i in range(2)],
                  'slots/prefixes/factors',census,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('audit','verify','wide','bench','memory','profile'))
    p.add_argument('--seed',type=int,default=3361)
    p.add_argument('--n',type=int,default=400)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('split-prefix',)+POLICIES)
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
