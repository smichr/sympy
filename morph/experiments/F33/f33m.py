"""F33m: exact cheap ordering prefixes at dense publication.
AI-assisted GPT-6.2. Research only, no production SymPy changes.
"""
from collections import Counter, defaultdict
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns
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

import f33l as L
from sympy.core import basic as CB
from functools import cmp_to_key

POLICIES=('control','head','head2','shallow')
MIN_SORT=12
ORDER=tuple(CB.ordering_of_classes)
CLASSES=(*X.R,s.Symbol,s.Pow,s.Mul,s.Add)
RANK={t:ORDER.index(t.__name__) for t in CLASSES if t.__name__ in ORDER}
COMPARE=Basic.compare
COMPATIBLE=len(RANK)==len(CLASSES) and all(t.compare is COMPARE for t in CLASSES)


class Decline(Exception):
    """No exact native ordering projection for this sort."""


def factor_key(a):
    """Exact Basic.compare key on supported flat factors; opaque Add/Mul.

    Basic.compare orders by class, content length, then lexicographic
    contents. Rational p,q order is NOT numerical magnitude. All plain
    Symbols have equal assumptions content. Add/Mul payload remains a
    Basic comparator, used only on exact class/arity ties.
    """
    t=type(a)
    if t in X.R:
        return RANK[t],a.p,a.q
    if t is s.Symbol:
        if a._assumptions_orig or type(a.name) is not str:
            raise Decline
        return RANK[t],a.name
    if t is s.Pow:
        if len(a.args)!=2:
            raise Decline
        return RANK[t],factor_key(a.args[0]),factor_key(a.args[1])
    if t is s.Mul or t is s.Add:
        return RANK[t],len(a.args),B.CMP(a)
    raise Decline


def head_key(a):
    if type(a) is s.Mul:
        if not 2<=len(a.args)<K.WIDTH:
            raise Decline
        return RANK[s.Mul],len(a.args),factor_key(a.args[0]),B.CMP(a)
    return factor_key(a)


def head2_key(a):
    if type(a) is s.Mul:
        if not 2<=len(a.args)<K.WIDTH:
            raise Decline
        return (RANK[s.Mul],len(a.args),factor_key(a.args[0]),
                factor_key(a.args[1]),B.CMP(a))
    return factor_key(a)


def shallow_key(a):
    if type(a) is s.Mul:
        if not 2<=len(a.args)<K.WIDTH:
            raise Decline
        return RANK[s.Mul],len(a.args),tuple(map(factor_key,a.args))
    return factor_key(a)


KEYS={'head':head_key,'head2':head2_key,'shallow':shallow_key}


def sort_products(out,ends,st,policy):
    # No speculative wide-key construction where J's certified comparator
    # already has a consumer. Small sorts are cheaper with ordinary compare.
    if (policy=='control' or ends or len(out)<MIN_SORT or not COMPATIBLE
        or Basic.compare is not COMPARE or tuple(CB.ordering_of_classes)!=ORDER):
        J.sort_products(out,ends,st)
        return
    try:
        out.sort(key=KEYS[policy])
    except Decline:
        # Key extraction is finished before Python compares/sorts. Even
        # if a comparison declined, original order need not be recovered
        # for admitted unequal terms; key extraction is the only decline here.
        st['order key declines']+=1
        J.sort_products(out,ends,st)
    else:
        st['order key sorts']+=1
        st['order key entries']+=len(out)


def merge_boundary(node, changed, d, st, shared, compared, policy):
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
        key = K.canonical_product(k, st, shared)
        if key is not None and not (len(key)==1 and type(key[0]) is s.Add):
            st['certified products'] += 1
            K.collect(contributions,v,key,st)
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
            K.collect(contributions,c,key,st)

    constant = contributions.pop((),0)
    if type(source) is s.Add:
        out = K.sparse_merge(node,roots,changed,contributions,constant,st)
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
            key=K.normalized_key(key,st)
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
    ends={}
    for k,v in contributions.items():
        a=G.raw_product(K.ordinary_key(k),v)
        out.append(a)
        if compared and len(k)>=K.WIDTH and type(a) is s.Mul:
            end=K.flat_count(k)+int(v!=1)
            if end>=K.WIDTH:
                ends[id(a)]=end
                st['wide comparison certificates']+=1
    if compared:
        sort_products(out,ends,st,policy)
    else:
        out.sort(key=B.CMP)
    if constant:
        out.insert(0,s.Rational(constant))
    st['native boundary publications'] += 1
    st['native boundary changed survivors'] += len(contributions)
    return s.Add._from_args(tuple(out), is_commutative=True)


def merge_delta(node, changed, d, handoff, lazy, shared, compared, policy):
    """Merge certified normalized contributions, without obligatory publication."""
    body, st = node.body, node.stats
    source = body.source
    if type(source) is not s.Add:
        return merge_boundary(node, changed, d, st, shared, compared, policy)
    dflat = K.normalize_flat(d, st, "tail")
    if dflat is None:
        st['local normalization boundaries'] += 1
        return merge_boundary(node, changed, d, st, shared, compared, policy)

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
    __slots__ = ('shared','compared','policy')

    def __init__(self, node, changed, d, shared, compared, policy):
        super().__init__(node, changed, d)
        self.shared=shared
        self.compared=compared
        self.policy=policy

    def materialize(self, st):
        if self.result is MISS:
            st['resolved pending merges'] += 1
            d = K.resolve(self.d, st,self.shared)
            self.result = merge_delta(self.node, self.changed, d, True, False, self.shared,self.compared,self.policy)
            if isinstance(self.result, Z.Contribution):
                st['resolved native contributions'] += 1
            elif type(self.result) in X.R:
                st['resolved scalar expressions'] += 1
            elif type(self.result) is not s.Add:
                st['resolved other expressions'] += 1
        else:
            st['borrowed pending results'] += 1
        return self.result


class Session(L.Adaptive):
    """Adaptive F33l with one explicit dense publication ordering policy."""
    def __init__(self,source,policy):
        assert policy in POLICIES
        super().__init__(source)
        self.order_policy=policy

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
        policy=self.order_policy
        hashes,seeks=st['prefix hashes established'],st['sparse outer terms']
        repeat,keep=self.repeat,self.keep
        proof=K.SuffixCompare(st,self.certificates,self.stable,self.slices,shared)

        def term_plain(node,i,t):
            native=False
            selected=I.sparse_outer(node,i,t,vals,'suffix',st)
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
                    return v, K.tagged(AddKey,residual,st), hit, native
                return v, K.tagged(AddTailKey,residual,st), hit, native
            return v, tuple(residual), hit, native

        def term_retained(node,i,t):
            native=False
            prefix=None
            edits=None
            same=False
            planned=(L.sparse_prefix(node,i,t,vals,st,keep)
                     if len(t.factors)>=K.WIDTH-1 and t.sums else None)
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
                    key=L.inherited_key(node,i,residual,adds,hit,edits,prefix,same,repeat,keep,st)
                    return v,key,hit,native
                if prefix is not None:
                    st['retained prefix flattened']+=1
                    return v, FlatKey(chain(prefix.items,residual)), hit, native
                return v, FlatKey(residual), hit, native
            if prefix is not None:
                st['retained prefix flattened']+=1
                return v, prefix.items+tuple(residual), hit, native
            return v, tuple(residual), hit, native

        term = term_retained if self.promoted else term_plain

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
                    K.collect(d,v,key,st)
            if not changed:
                return node.body.source, False
            if nested:
                st['nested changes'] += 1
            if native:
                proof.coalesce(d)
                if self.relay and nested and any(K.pending_count(key) for key in d):
                    st['pending merges'] += 1
                    return PendingMerge(node, changed, d, shared,compared,policy), True
                d = K.resolve(d.items(), st,shared)
            return merge_delta(node, changed, d, nested, self.lazy, shared, compared,policy), True

        result = sum_node(self.root, False)[0]
        if self.lazy:
            for n, _ in memo.values():
                if isinstance(n, DeltaAdd) and n.expr is None:
                    st['unmaterialized child deltas'] += 1
                    st['avoided retained terms'] += n.live
                    st['avoided incoming terms'] += len(n.incoming)
                elif isinstance(n, E.PendingMerge) and n.result is MISS:
                    st['unresolved pending merges'] += 1
        if not self.promoted and st['prefix hashes established']>hashes and st['sparse outer terms']>seeks:
            self.promoted=True
            st['adaptive promotions']+=1
        return result

def make_session(e,policy):
    if policy not in POLICIES:
        return L.make_session(e,policy)
    return Session(e,policy)


workload=L.workload


def check(e, ds, counts, policies=POLICIES):
    original=s.srepr(e)
    ref=L.make_session(e,'adaptive')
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
            counts[p,'L structural']+=1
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


def order_oracle():
    rng=Random(3413)
    xs=s.symbols('x:12')
    nums=[s.Integer(i) for i in range(-5,6)]
    nums += [s.Rational(i,j) for i in range(-5,6) for j in (2,3,7)]
    pool=nums+list(xs)+[x**i for x in xs for i in (2,3,13)]
    for _ in range(240):
        a,b,c=rng.sample(xs,3)
        # Nonflat, held, duplicate/long common prefixes, varied exact
        # numeric classes and numerators/denominators. Opaque Add payloads
        # may include a supported or unsupported subtree.
        z=a+rng.choice(nums)*b+c
        pool.extend([z, a*z, rng.choice(nums)*a*b*z,
                     a**2*z, a**2*b*(z+1), (z+1)**2*a,
                     s.Mul(2,a,b,z,evaluate=False)])
    trials=Counter()
    for policy,key in KEYS.items():
        # Exact comparison including equality and stable duplicate order.
        for j in range(6000):
            a=rng.choice(pool)
            b=a if j%11==0 else rng.choice(pool)
            ka,kb=key(a),key(b)
            assert ((ka>kb)-(ka<kb))==Basic.compare(a,b),(policy,a,b)
            trials[policy,'pair checks']+=1
        for j in range(160):
            a=rng.sample(pool,rng.randint(12,100))
            a += [a[0],a[-1]]
            ref=sorted(a,key=B.CMP)
            sort_products(a,{},Counter(),policy)
            assert all(x is y for x,y in zip(a,ref,strict=True)),policy
            trials[policy,'sort checks']+=1
        # Exact whole-sort fallback for unknown or assumed Symbol, and
        # changed runtime class-order table. Use identity to test stability.
        for bad in (s.sin(xs[0]),s.Symbol('x0',positive=True)):
            seq=rng.sample(pool,23)+[bad]
            ref=sorted(seq,key=B.CMP)
            st=Counter();sort_products(seq,{},st,policy)
            assert st['order key declines']==1 and not st['order key sorts']
            assert all(x is y for x,y in zip(seq,ref,strict=True))
            trials[policy,'fallback checks']+=1
        old=CB.ordering_of_classes
        try:
            CB.ordering_of_classes=list(reversed(old))
            seq=rng.sample(pool,24)
            ref=sorted(seq,key=B.CMP)
            st=Counter();sort_products(seq,{},st,policy)
            assert not st['order key sorts']
            assert all(x is y for x,y in zip(seq,ref,strict=True))
            trials[policy,'fallback checks']+=1
        finally:
            CB.ordering_of_classes=old
        # Unsupported opaque child is still exactly ordered by Basic.compare.
        seq=[xs[0]*xs[1]*(s.sin(xs[2])+i) for i in range(1,25)]
        rng.shuffle(seq)
        ref=sorted(seq,key=B.CMP)
        st=Counter();sort_products(seq,{},st,policy)
        assert all(x is y for x,y in zip(seq,ref,strict=True))
        trials[policy,'opaque sort checks']+=1
    print('order oracle',dict(trials),flush=True)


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
    assert counts['head2','boundary posting publications']
    assert counts['head2','retained exact cancellations']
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
    # Exercise the newly optimized boundary, which small random cases
    # often do not reach. Retained, wide and fallback controls are above.
    e,ds=workload('reported/partial/12')
    check(e,ds,counts)
    assert counts['head2','order key sorts']
    assert not counts['control','order key sorts']
    order_oracle()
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


def verify_dense(seed,n):
    """Force medium sized, narrow nonflat publications, not just key oracles."""
    rng=Random(seed)
    a,b,c,x,y,z=s.symbols('a b c x y z')
    us=s.symbols('u:40')
    vs=(s.Integer(-2),s.Integer(-1),s.S.One,s.Integer(2),s.Rational(2,3),s.Rational(-1,2))
    counts=Counter()
    for j in range(n):
        terms=[]
        for i in range(rng.randint(16,32)):
            flat=us[i]*x**rng.randint(1,4) if i%3 else us[i]
            left=a*x+b*y+z+rng.randint(1,4)
            right=c*y+z+2
            terms.append(rng.choice(vs)*flat*left*(right if i%4==0 else 1))
            if i%7==0:
                terms.append(-flat*(a*x+b*y+z+2))
        e=s.Add(*terms)+s.Add(*us[:5])+3
        d={a:rng.choice(vs),b:rng.choice(vs)}
        ds=[d,{a:0,b:0},{a:0,b:0,z:0},
            {a:s.Rational(2,3),b:-1,c:1},
            {a:1,us[j%len(us)]:0},{b:-2,x:1},d]
        check(e,ds,counts)
    assert counts['head2','order key sorts']
    print('dense verify',seed,n,dict(counts),flush=True)


def sort_only(label,reps,modes):
    """Diagnostic capture of actual F33l boundaries, never patch during timing.

    One local, single-threaded interception to acquire prebuilt ordinary
    lists in their actual pre-sort order. Restore original function in
    finally. Compare candidate sort time alone, not whole substitution.
    """
    e,ds=workload(label)
    batches=[]
    original=J.sort_products
    def capture(out,ends,st):
        batches.append((tuple(out),dict(ends)))
        return original(out,ends,st)
    try:
        J.sort_products=capture
        ss=L.make_session(e,'adaptive')
        for d in ds:ss.run(d)
    finally:
        J.sort_products=original
    refs=[]
    for parts,ends in batches:
        seq=list(parts)
        original(seq,ends,Counter())
        refs.append(seq)
    times=defaultdict(list)
    for j in range(reps):
        for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
            st=Counter()
            start=perf_counter_ns()
            for _ in range(4):
                for parts,ends in batches:
                    seq=list(parts)
                    if mode=='adaptive':
                        original(seq,ends,st)
                    else:
                        sort_products(seq,ends,st,mode)
            times[mode].append((perf_counter_ns()-start)/4e6)
            for (parts,ends),want in zip(batches,refs,strict=True):
                seq=list(parts)
                if mode=='adaptive':original(seq,ends,Counter())
                else:sort_products(seq,ends,Counter(),mode)
                assert all(a is b for a,b in zip(seq,want,strict=True))
    print(label,'isolated sort batches',len(batches),'entries',sum(len(p) for p,_ in batches),
          'median ms',{m:round(median(t),4) for m,t in times.items()},flush=True)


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
        ps=pstats.Stats(prof)
        exact={name:(nc,cc) for (file,line,name),(cc,nc,tt,ct,callers) in ps.stats.items()
               if file.endswith('/sympy/core/basic.py') and name in ('__hash__','compare')}
        print('exact Basic calls (total/primitive)',exact,flush=True)
        for order in ('cumulative','time'):
            pstats.Stats(prof).strip_dirs().sort_stats(order).print_stats(35)


def bench(reps,labels,modes,warm):
    for label in labels:
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        ref=L.make_session(e,'adaptive')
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
                    if mode in POLICIES or mode in ('d','e','memo','emit','merge','sparse','carry','all','tail','suffix','hash','both','prefix','split','split-prefix','split-fresh','adaptive'):
                        assert _aresame(a,t), (label,mode,a,t)
                    if not _aresame(a,b):
                        assert Z.poly_equal(a,b),(label,mode,a,b)
                        differences[mode]+=1
                counts[mode]=dict(ss.stats) if ss is not None else {}
        print(label,'retained' if warm else 'cold',
              {k:round(median(v),4) for k,v in times.items()},
              'diffs',dict(differences),'counts',counts,flush=True)


def cpu_bench(reps,loops,labels,modes):
    """Longer paired retained-session samples: wall and process CPU.

    Recreate each session and warm one map outside the sample. Between
    timed sequences clear global caches outside both clocks, retain the
    session. Report per-sequence medians and median paired CPU ratios to
    the actual adaptive policy. This distinguishes scheduling noise from
    CPU cost; it is a different long-lived-session workload.
    """
    for label in labels:
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        ref=L.make_session(e,'adaptive')
        targets=[ref.run(d) for d in ds]
        wall=defaultdict(list);cpu=defaultdict(list);diffs=Counter()
        for j in range(reps):
            for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
                clear_cache()
                ss=make_session(e,mode)
                ss.run(ds[0])
                w=c=0
                for _ in range(loops):
                    clear_cache()
                    t=perf_counter_ns();u=process_time_ns()
                    got=[ss.run(d) for d in ds]
                    c+=process_time_ns()-u;w+=perf_counter_ns()-t
                    for a,b,refout in zip(got,want,targets):
                        assert _aresame(a,refout),(label,mode)
                        if not _aresame(a,b):
                            assert Z.poly_equal(a,b),(label,mode)
                            diffs[mode]+=1
                wall[mode].append(w/loops/1e6)
                cpu[mode].append(c/loops/1e6)
        paired={mode:round(median(a/b for a,b in zip(cpu['adaptive'],cpu[mode])),4)
                for mode in modes}
        print(label,'paired',reps,'loops',loops,'wall ms',
              {m:round(median(t),4) for m,t in wall.items()},'CPU ms',
              {m:round(median(t),4) for m,t in cpu.items()},
              'paired CPU ratios',paired,'diffs',dict(diffs),flush=True)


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
    p.add_argument('command',choices=('audit','verify','wide','dense','sort-only','cpu-bench','bench','memory','profile'))
    p.add_argument('--seed',type=int,default=3361)
    p.add_argument('--n',type=int,default=400)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('adaptive',)+POLICIES)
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
    elif args.command=='dense':verify_dense(args.seed,args.n)
    elif args.command=='sort-only':sort_only(args.select[0],args.reps,tuple(args.modes))
    elif args.command=='cpu-bench':cpu_bench(args.reps,args.n,args.select,tuple(args.modes))
    elif args.command=='memory':memory(args.select,args.modes,args.reps)
    elif args.command=='profile':profile(args.select[0],args.modes)
    else:bench(args.reps,args.select,tuple(args.modes),args.warm)
