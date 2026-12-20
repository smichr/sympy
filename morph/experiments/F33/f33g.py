"""F33g: certified surviving-contribution publication.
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
from f33e import DeltaAdd, MISS

POLICIES = ('emit', 'merge', 'sparse')

def canonical_product(key, st):
    """Certificate for product of admitted distinct nonnumeric bases.

    The consumer has ordinary canonical Add factors (source or published
    child), not unresolved carriers. Distinct base checks are exact.
    No pure scalar times Add is sent through raw Mul publication.
    """
    bases = set()
    prev = None
    ordered = True
    for a in key:
        if type(a) is s.Add or X.plain(a):
            b = a
        elif (type(a) is s.Pow and X.plain(a.base)
              and type(a.exp) in X.R and a.exp.is_Integer and a.exp > 1):
            b = a.base
        else:
            return None
        if b in bases:
            return None
        bases.add(b)
        if prev is not None and Basic.compare(prev, a) >= 0:
            ordered = False
        prev = a
    if ordered:
        return key
    sorted_key = tuple(sorted(key, key=B.CMP))
    if not X.ordered(sorted_key):
        return None
    st['reordered products'] += 1
    return sorted_key


def raw_product(key, v):
    if not key:
        return s.Rational(v)
    if v == 1:
        return key[0] if len(key) == 1 else s.Mul._from_args(key, is_commutative=True)
    return s.Mul._from_args((s.Rational(v),)+key, is_commutative=True)


def emit_product(key, v, st):
    k = canonical_product(key, st)
    if k is not None and not (len(k)==1 and type(k[0]) is s.Add and v!=1):
        st['certified products'] += 1
        return raw_product(k, v)
    st['ordinary changed products'] += 1
    return s.Mul(s.Rational(v), *key)


def sparse_merge(node, roots, changed, contributions, constant, st):
    """Choose exact posting probes only if cheaper than a retained scan.

    A plain residual base is a necessary witness, not an equality proof.
    Postings also contain nested occurrences, so compare complete keys.
    No witnesses means no shortcut. The count bound is computed before
    visiting any candidates, not a speculative search.
    """
    first = int(type(roots[0]) in X.R)
    live = len(roots)-first-len(changed)
    if len(contributions)>=live:
        return None
    if node.index is None:
        return None
    postings = node.index
    requests = []
    bound = 0
    for key in contributions:
        best = None
        for a in key:
            b = a.base if type(a) is s.Pow else a
            if not X.plain(b):
                continue
            pp = postings.get(b, ())
            if best is None or len(pp)<len(best):
                best=pp
            if not best:
                break
        if best is None:
            return None
        bound += len(best)
        if bound>=live:
            return None
        requests.append((key,best))
    removed = set(changed)
    if first:
        constant += X.number(roots[0])
    for key,positions in requests:
        for i in positions:
            st['boundary posting visits'] += 1
            if i in changed:
                continue
            c,k = F.entry(roots[i])
            if k != key:
                continue
            removed.add(i)
            v = c+contributions[key]
            st['retained exact matches'] += 1
            if v:
                contributions[key] = v
            else:
                st['retained exact cancellations'] += 1
                del contributions[key]
            break
    st['boundary posting publications'] += 1
    return E.publish(roots,first,removed,contributions.items(),constant,
                     len(roots)-first-len(removed),st)


def merge_boundary(node, changed, d, st, policy):
    """Same ordinary result contract; normalize only changed contributions.

    Emit isolates avoidance of generic Mul. Merge additionally collects
    complete exact keys at the Add receiver rather than flattened Exprs.
    Retained keys are acquired only for this receiver/map; retain the
    original ordinary term where no collision requires a new coefficient.
    """
    source = node.body.source
    roots = source.args if type(source) is s.Add else (source,)
    if policy == 'emit':
        out = [a for i,a in enumerate(roots) if i not in changed]
        st['ordinary retained terms'] += len(out)
        out.extend(emit_product(k,v,st) for k,v in d.items())
        st['ordinary sum publications'] += 1
        return s.Add(*out)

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
    if policy=='sparse' and type(source) is s.Add:
        out = sparse_merge(node,roots,changed,contributions,constant,st)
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
    out.extend(raw_product(k,v) for k,v in contributions.items())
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
    dflat = C.normalized(d, st)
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
            d = E.resolve(self.d, st)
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
                d = E.resolve(d.items(), st)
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
    if policy in ('d','e','memo'):
        return F.make_session(e,policy)
    return Session(e,policy)

def workload(label):
    if label.startswith('survive-sparse/'):
        _,size,count=label.split('/')
        n,c=int(size),int(count)
        a,u,x,y,z=s.symbols('a u x y z')
        rs=s.symbols('r:'+str(n))
        e=u*(a*x+y+2)+s.Add(*(r*z for r in rs))+1
        ds=[{a:s.Integer(i%3-1)} for i in range(c)]
        return e,ds
    return F.workload(label)

def check(e, ds, counts, policies=POLICIES):
    original=s.srepr(e)
    ref=F.Session(e,'memo')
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
            counts[p,'F structural']+=1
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
    assert counts['sparse','boundary posting publications']
    assert counts['sparse','retained exact cancellations']
    # Test raw product certificate against ordinary Mul directly.
    rng=Random(397)
    factors=[x,y,z,x**2,y**3,2+x+y,2-x-y,x+y,z-y, z+x]
    trials=Counter()
    for _ in range(3000):
        k=tuple(rng.choices(factors,k=rng.randrange(6)))
        v=rng.choice([-2,-1,1,2,s.Rational(2,3)])
        key=canonical_product(k,trials)
        if key is None or (len(key)==1 and type(key[0]) is s.Add and v!=1):
            trials['ordinary declines']+=1
            continue
        assert _aresame(raw_product(key,v),s.Mul(s.Rational(v),*k)),(key,v)
        trials['raw oracle checks']+=1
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
    print('raw oracle',dict(trials))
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
        ref=F.Session(e,'memo')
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
                    if mode in POLICIES or mode in ('d','e','memo'):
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
    p.add_argument('--modes',nargs='+',default=('d','e','memo')+POLICIES)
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
