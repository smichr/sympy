"""F33h: carry product certificates from acquisition to publication.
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
from sympy.core.basic import _cmp_name
from f33e import DeltaAdd, MISS

POLICIES = ('carry', 'all', 'tail')


class FlatKey(tuple):
    """Surviving subtuple of source flat factors, no newly inserted base."""
    __slots__ = ()


class AddKey(tuple):
    """FlatKey prefix and one ordinary Add or guaranteed DeltaAdd tail."""
    __slots__ = ()


class AddTailKey(tuple):
    """Certified flat prefix; two or more Add tail factors need a proof."""
    __slots__ = ()


def tail_start(key):
    i=len(key)
    while i and (type(key[i-1]) is s.Add or isinstance(key[i-1],DeltaAdd)):
        i-=1
    return i


def canonical_product(key, st):
    """Only re-certify where the producer could not preserve the proof."""
    if type(key) is FlatKey or type(key) is AddKey:
        st['borrowed product certificates'] += 1
        st['avoided product factor checks'] += len(key)
        return key
    if type(key) is AddTailKey:
        first=tail_start(key)
        st['Add tail proof requests']+=1
        st['Add tail proof factor bound']+=len(key)-first
        suffix=G.canonical_product(key[first:],st)
        if suffix is not None:
            st['borrowed product certificates']+=1
            st['avoided product factor checks']+=first
            return key[:first]+suffix
        st['Add tail proof declines']+=1
        return None
    st['local product recertifications']+=1
    return G.canonical_product(key,st)


def resolve(items, st):
    """Same result contract as F33e; keep exact certificates on resolution.

    FlatKey contains no provisional carriers. AddKey and AddTailKey
    allow only DeltaAdd provisional factors in the Add suffix, whose
    publication preserves Add shape. Newly inserted factors and
    unresolved PendingMerge are not certified. All uncertified tuples follow the original resolution.
    """
    out={}
    for key,v in items:
        if type(key) is AddKey:
            a=key[-1]
            if isinstance(a,DeltaAdd):
                a=a.materialize(st)
                assert type(a) is s.Add
                key=AddKey((*key[:-1],a))
                st['resolved keys']+=1
                st['resolved certified tails']+=1
        elif type(key) is AddTailKey:
            first=tail_start(key)
            suffix=[]
            pending=False
            for a in key[first:]:
                if isinstance(a,DeltaAdd):
                    a=a.materialize(st)
                    assert type(a) is s.Add
                    pending=True
                suffix.append(a)
            if pending:
                key=AddTailKey((*key[:first],*suffix))
                st['resolved keys']+=1
                st['resolved certified tails']+=1
        elif type(key) is not FlatKey and any(isinstance(a,E.PENDING) for a in key):
            parts=[]
            for a in key:
                if isinstance(a,E.PENDING):
                    a=a.materialize(st)
                    if isinstance(a,Z.Contribution):
                        v*=a.coefficient
                        if not v:
                            st['resolved zeros']+=1
                            break
                        parts.extend(a.factors)
                        continue
                    if type(a) in X.R:
                        v*=X.number(a)
                        if not v:
                            st['resolved zeros']+=1
                            break
                        continue
                parts.append(a)
            key=tuple(parts)
            st['resolved keys']+=1
        Z.add_contribution(out,v,key,st)
    return out


def normalize_flat(d,st,policy):
    """Borrow the existing private map when every key is certified flat."""
    if policy in ('all','tail'):
        proved=True
        for k in d:
            typ=type(k)
            if typ is AddKey or typ is AddTailKey:
                st['known nonflat maps']+=1
                return None
            if typ is not FlatKey and k:
                proved=False
        if proved:
            st['borrowed flat maps']+=1
            st['borrowed flat entries']+=len(d)
            return d
    return C.normalized(d,st)


def merge_boundary(node, changed, d, st, policy):
    """Same ordinary result contract; normalize only changed contributions.

    G's exact key collection is unchanged. A producer certificate
    avoids a fresh local proof for surviving subtuples.
    Retained keys are acquired only for this receiver/map; retain the
    original ordinary term where no collision requires a new coefficient.
    """
    source = node.body.source
    roots = source.args if type(source) is s.Add else (source,)
    contributions = {}
    for k,v in d.items():
        key = canonical_product(k, st)
        if key is not None and not (len(key)==1 and type(key[0]) is s.Add):
            st['certified products'] += 1
            Z.add_contribution(contributions,v,key,st)
            continue
        # Repeated bases, a lone Add (possibly scaled), or new shapes:
        # ask ordinary Mul only about this changed contribution.
        st['ordinary changed products'] += 1
        expr = s.Mul(s.Rational(v), *k)
        for a in expr.args if type(expr) is s.Add else (expr,):
            if type(a) in X.R:
                c,key = X.number(a),()
            else:
                c,key = F.entry(a)
            Z.add_contribution(contributions,c,key,st)

    constant = contributions.pop((),0)
    if type(source) is s.Add:
        out = G.sparse_merge(node,roots,changed,contributions,constant,st)
        if out is not None:
            return out
    live = len(roots)-len(changed)
    out = []
    if live:
        # No permanent materialized factor-key index. Visit unchanged
        # terms once and extract their exact term entries.
        for i,a in enumerate(roots):
            if i in changed:
                continue
            st['retained key visits'] += 1
            if type(a) in X.R:
                constant += X.number(a)
                continue
            c,key = F.entry(a)
            incoming = contributions.pop(key,None)
            if incoming is None:
                out.append(a)
            else:
                st['retained exact matches'] += 1
                v=c+incoming
                if v:
                    contributions[key]=v
                else:
                    st['retained exact cancellations'] += 1
    # Keys canonical either by local certificate or ordinary Mul. They
    # contain no sole Add; only Add terms which really survive are emitted.
    out.extend(G.raw_product(k,v) for k,v in contributions.items())
    out.sort(key=B.CMP)
    if constant:
        out.insert(0,s.Rational(constant))
    st['native boundary publications'] += 1
    st['native boundary changed survivors'] += len(contributions)
    return s.Add._from_args(tuple(out), is_commutative=True)


def merge_delta(node, changed, d, handoff, lazy, policy):
    """Merge certified normalized contributions, without obligatory publication."""
    body, st = node.body, node.stats
    source = body.source
    if type(source) is not s.Add:
        return merge_boundary(node, changed, d, st, policy)
    dflat = normalize_flat(d, st, policy)
    if dflat is None:
        st['local normalization boundaries'] += 1
        return merge_boundary(node, changed, d, st, policy)

    roots = source.args
    constant = X.number(roots[0]) if type(roots[0]) in X.R else 0
    first = int(bool(constant))
    constant += dflat.pop((), 0)
    removed = set(changed)
    retained = len(roots) - first - len(removed)
    incoming = {}
    for key, v in dflat.items():
        if retained:
            i = node.lookup(key)
            if i is not None and i not in changed:
                removed.add(i)
                v += body.terms[i].coefficient
                st['retained collisions'] += 1
                if not v:
                    st['retained cancellations'] += 1
                    continue
        incoming[key] = v

    live = len(roots) - first - len(removed)
    assert live >= 0
    if handoff and live + len(incoming) + bool(constant) <= 1:
        if live:
            # Existing survivor can be borrowed without rebuilding it.
            st['single retained handoffs'] += 1
            return next(a for i, a in enumerate(roots) if i >= first and i not in removed)
        st['native delta handoffs'] += 1
        if constant or not incoming:
            return Z.Contribution(constant, ())
        k, v = next(iter(incoming.items()))
        return Z.Contribution(v, k)

    if handoff and lazy:
        st['deferred child deltas'] += 1
        st['deferred retained terms'] += live
        st['deferred incoming terms'] += len(incoming)
        return DeltaAdd(source, first, removed, incoming, constant, live)
    return E.publish(roots, first, removed, incoming.items(), constant, live, st)


class PendingMerge(E.PendingMerge):
    """An unresolved receiver result, scoped to the current substitution.

    Unlike DeltaAdd, this promises neither Add shape nor nonzero value.
    The request contains only borrowed source/node, changed positions and
    provisional contributions. No projection is rerun when it is consumed.
    """
    __slots__ = ('policy',)

    def __init__(self, node, changed, d, policy):
        super().__init__(node, changed, d)
        self.policy = policy

    def materialize(self, st):
        if self.result is MISS:
            st['resolved pending merges'] += 1
            d = resolve(self.d, st)
            self.result = merge_delta(self.node, self.changed, d, True, False, self.policy)
            if isinstance(self.result, Z.Contribution):
                st['resolved native contributions'] += 1
            elif type(self.result) in X.R:
                st['resolved scalar expressions'] += 1
            elif type(self.result) is not s.Add:
                st['resolved other expressions'] += 1
        else:
            st['borrowed pending results'] += 1
        return self.result


class Session(D.Session):
    def __init__(self, source, policy, stats=None):
        assert policy in POLICIES
        self.publication_policy = policy
        super().__init__(source, 'meet', stats)
        self.lazy = self.relay = True
        self.certificates = {}
        self.slices = True
        self.stable = set()

    def new_node(self, body):
        self.stable.add(id(body.source))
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
        proof = F.Compare(st, self.certificates, self.stable, self.slices)

        def term(t):
            v = t.coefficient
            residual = []
            hit = False
            native = False
            for b, p, a in t.factors:
                n = vals.get(b, MISS)
                if n is MISS:
                    residual.append(a)
                else:
                    hit = True
                    if not n:
                        st['zero short circuits'] += 1
                        return 0, (), True, native
                    if n != 1:
                        v *= n**p if p != 1 else n
            if not t.sums:
                return v, FlatKey(residual), hit, native
            inherited=True
            adds=0
            for child, source in zip(t.sums, (a for a in t.source.args if type(a) is s.Add), strict=True):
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
                v, key, hit, handed = term(node.body.terms[i])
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
                if self.relay and nested and any(
                        isinstance(a, E.PENDING) for key in d for a in key):
                    st['pending merges'] += 1
                    return PendingMerge(node, changed, d, self.publication_policy), True
                d = resolve(d.items(), st)
            return merge_delta(node, changed, d, nested, self.lazy, self.publication_policy), True

        result = sum_node(self.root, False)[0]
        if self.lazy:
            for n, _ in memo.values():
                if isinstance(n, DeltaAdd) and n.expr is None:
                    st['unmaterialized child deltas'] += 1
                    st['avoided retained terms'] += n.live
                    st['avoided incoming terms'] += len(n.incoming)
                elif isinstance(n, PendingMerge) and n.result is MISS:
                    st['unresolved pending merges'] += 1
        return result


def make_session(e,policy):
    if policy in ('d','e','memo','emit','merge','sparse'):
        return G.make_session(e,policy)
    return Session(e,policy)

def workload(label):
    if label.startswith(('factor-width/','factor-tail/')):
        kind,width,terms,count=label.split('/')
        n,t,c=map(int,(width,terms,count))
        a,u,v=s.symbols('a u v')
        xs=s.symbols('x:'+str(n))
        ys=s.symbols('y:'+str(t))
        zs=s.symbols('z:'+str(t))
        flat=s.Mul(*xs)
        if kind=='factor-tail':
            ws=s.symbols('w:'+str(t))
            e=s.Add(*(flat*ys[i]*(2+zs[i]+a*ys[i])*(3+ws[i]+a*zs[i])
                      for i in range(t)))+v
        else:
            e=s.Add(*(flat*ys[i]*(2+zs[i]+a*ys[i]) for i in range(t)))+v
        ds=[{a:s.Integer(i%3-1)} for i in range(c)]
        return e,ds
    return G.workload(label)

def check(e, ds, counts, policies=POLICIES):
    original=s.srepr(e)
    ref=G.Session(e,'sparse')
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
            counts[p,'G structural']+=1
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
    assert counts['all','boundary posting publications']
    assert counts['all','retained exact cancellations']
    # Source subtuples retain distinctness and ordering even when many
    # powers and plain factors disappear. One surviving Add is a tail.
    rng=Random(398)
    xs=s.symbols('p:12')
    trials=Counter()
    for _ in range(3000):
        original=s.Mul(*(x**rng.randint(1,4) for x in xs))
        keep=tuple(x for x in original.args if rng.randrange(2))
        key=FlatKey(keep)
        v=rng.choice([-2,-1,1,2,s.Rational(2,3)])
        assert _aresame(G.raw_product(key,v),s.Mul(s.Rational(v),*keep))
        trials['flat subtuple checks']+=1
        tail=2+x+y
        key=AddKey((*keep,tail))
        if keep or v==1:
            assert _aresame(G.raw_product(key,v),s.Mul(s.Rational(v),*key))
            trials['one Add tail checks']+=1
    assert counts['carry','borrowed product certificates']
    assert counts['all','borrowed flat maps']
    assert counts['all','resolved certified tails']
    assert counts['tail','Add tail proof requests']
    assert counts['tail','Add tail proof declines']
    # Certificate is metadata only; tuple equality/hash semantics unchanged.
    for cls in (FlatKey,AddKey,AddTailKey):
        plain=(x,y)
        tagged=cls(plain)
        assert tagged==plain and hash(tagged)==hash(plain)
        assert {tagged:1}[plain]==1
    # Direct multi-tail proof exercises both reordering and equality.
    counts2=Counter()
    tail=(3+x+y,2+x+y)
    key=AddTailKey((x**2,*tail))
    normalized=canonical_product(key,counts2)
    assert _aresame(G.raw_product(normalized,2),s.Mul(2,*key))
    assert canonical_product(AddTailKey((x**2,tail[0],tail[0])),counts2) is None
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
    print('inherited proof oracle',dict(trials))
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
        ref=G.Session(e,'sparse')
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
                    if mode in POLICIES or mode in ('d','e','memo','emit','merge','sparse'):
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
    p.add_argument('command',choices=('audit','verify','bench','memory','profile'))
    p.add_argument('--seed',type=int,default=3361)
    p.add_argument('--n',type=int,default=400)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('merge','sparse')+POLICIES)
    p.add_argument('--select',nargs='+',default=['reported/partial/12','tiny/60/2/12','tiny/60/6/12',
        'nested/500/12','cancel/500/12','relay-deep/500/12',
        'pair/500/12','pair-mixed/500/12','pair-different/500/12',
        'pair-cross/500/12','pair-survive/500/12','retain-sparse/500/12','pair-ordinary/500/12',
        'shape-collision/60/12','independent/40/6','retained-equal/40/6'])
    args=p.parse_args()
    print(sys.version,s.__version__,s.__file__,flush=True)
    if args.command=='audit':audit()
    elif args.command=='verify':verify(args.seed,args.n)
    elif args.command=='memory':memory(args.select,args.modes,args.reps)
    elif args.command=='profile':profile(args.select[0],args.modes)
    else:bench(args.reps,args.select,tuple(args.modes),args.warm)
