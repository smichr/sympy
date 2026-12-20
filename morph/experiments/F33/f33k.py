"""F33k: exact native split keys borrowing a flat prefix across spellings.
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

POLICIES = ('split-fresh', 'split', 'split-prefix')
WIDTH=32


class Prefix(NamedTuple):
    """Immutable exact tuple plus one hash, scoped to a single map."""
    items: tuple
    digest: int


def new_prefix(items,st):
    st['prefix hashes established']+=1
    st['prefix factors hashed']+=len(items)
    return Prefix(items,hash(items))


class SplitKey:
    """Exact native key, NOT hash-compatible with an ordinary tuple.
    
    All dictionary inputs must use the same deterministic partition.
    Certificate provenance is metadata, ignored by equality/hash.
    New spellings share Prefix only when its certified contents survive.
    """
    __slots__=('prefix','tail','tag','digest')

    def __init__(self,prefix,tail,tag,st):
        object.__setattr__(self,'prefix',prefix)
        object.__setattr__(self,'tail',tail)
        object.__setattr__(self,'tag',tag)
        object.__setattr__(self,'digest',hash((prefix.digest,tail)))
        st['native split keys']+=1

    def __setattr__(self,name,value):
        raise AttributeError('immutable native key')

    def __delattr__(self,name):
        raise AttributeError('immutable native key')

    def __hash__(self):
        return self.digest

    def __eq__(self,other):
        if self is other:
            return True
        if type(other) is not SplitKey or self.digest!=other.digest:
            return False
        return (self.tail==other.tail and
                (self.prefix is other.prefix or
                 self.prefix.items==other.prefix.items))

    def __len__(self):
        return len(self.prefix.items)+len(self.tail)

    def __iter__(self):
        return chain(self.prefix.items,self.tail)

    def __getitem__(self,i):
        if isinstance(i,slice):
            return (self.prefix.items+self.tail)[i]
        if i<0:
            i+=len(self)
        n=len(self.prefix.items)
        if i<0:
            raise IndexError(i)
        return self.prefix.items[i] if i<n else self.tail[i-n]

    def replace_tail(self,tail,tag,shared,st):
        if shared:
            st['borrowed prefix hashes']+=1
            st['borrowed prefix hash factors']+=len(self.prefix.items)
            prefix=self.prefix
        else:
            prefix=new_prefix(self.prefix.items,st)
        return SplitKey(prefix,tail,tag,st)


def tail_item(a):
    # Deterministic classification for exact ordinary tuple equality.
    # Shape tokens are private F33f signature elements, not Expr.
    return (type(a) is s.Add or isinstance(a,DeltaAdd) or
            type(a) is tuple and len(a)==3 and a[0] is F.ADD)


def normalized_key(key,st):
    """Exactly one dictionary spelling for every tuple in these maps.
    
    Long keys ending in a nonempty Add/shape run use a split at that
    run, whether certified or not. All other keys remain tuples.
    Conversion is obligatory on collection and ordinary retained lookup.
    """
    if type(key) is SplitKey or len(key)<WIDTH or type(key) is FlatKey:
        return key
    n=len(key)
    i=n
    while i and tail_item(key[i-1]):
        i-=1
    if i==n:
        return key
    tag=type(key) if type(key) in (AddKey,AddTailKey) else None
    st['native key translations']+=1
    return SplitKey(new_prefix(tuple(key[:i]),st),tuple(key[i:]),tag,st)


def tagged(cls,parts,st):
    if len(parts)<WIDTH:
        return cls(parts)
    first=len(parts)-1 if cls is AddKey else H.tail_start(parts)
    return SplitKey(new_prefix(tuple(parts[:first]),st),tuple(parts[first:]),cls,st)


def collect(d,v,key,st):
    if v:
        # Small keys and already native keys should not pay translation
        # dispatch on every collection. The same gate is used by the
        # full ordinary-key translation.
        if type(key) is not SplitKey and len(key)>=WIDTH and type(key) is not FlatKey:
            key=normalized_key(key,st)
        Z.add_contribution(d,v,key,st)


def same_key(plain,key):
    if type(key) is SplitKey:
        n=len(key.prefix.items)
        return (len(plain)==len(key) and plain[:n]==key.prefix.items and
                plain[n:]==key.tail)
    return plain==key


def ordinary_key(key):
    if type(key) is SplitKey:
        return key.prefix.items+key.tail
    return J.ordinary_key(key)


def tag_of(key):
    return key.tag if type(key) is SplitKey else type(key)


def flat_count(key):
    if type(key) is SplitKey:
        return len(key.prefix.items) if key.tag in (AddKey,AddTailKey) else 0
    return J.flat_count(key)


def canonical_product(key,st,shared):
    if type(key) is not SplitKey:
        k=J.canonical_product(key,st,False)
        return normalized_key(k,st) if k is not None else None
    if key.tag is AddKey:
        st['borrowed product certificates']+=1
        st['avoided product factor checks']+=len(key)
        return key
    if key.tag is AddTailKey:
        st['Add tail proof requests']+=1
        st['Add tail proof factor bound']+=len(key.tail)
        suffix=G.canonical_product(key.tail,st)
        if suffix is not None:
            st['borrowed product certificates']+=1
            st['avoided product factor checks']+=len(key.prefix.items)
            if suffix is key.tail:
                st['borrowed canonical split keys']+=1
                return key
            return key.replace_tail(suffix,AddTailKey,shared,st)
        st['Add tail proof declines']+=1
        return None
    st['local product recertifications']+=1
    k=G.canonical_product(key,st)
    return normalized_key(k,st) if k is not None else None


def resolve(items, st, shared):
    """Same result contract as F33e; keep exact certificates on resolution.

    FlatKey contains no provisional carriers. AddKey and AddTailKey
    allow only DeltaAdd provisional factors in the Add suffix, whose
    publication preserves Add shape. Newly inserted factors and
    unresolved PendingMerge are not certified. All uncertified tuples follow the original resolution.
    """
    out={}
    for key,v in items:
        if type(key) is SplitKey and key.tag in (AddKey,AddTailKey):
            pending=False
            tail=[]
            for a in key.tail:
                if isinstance(a,DeltaAdd):
                    a=a.materialize(st)
                    assert type(a) is s.Add
                    pending=True
                tail.append(a)
            if pending:
                key=key.replace_tail(tuple(tail),key.tag,shared,st)
                st['resolved keys']+=1
                st['resolved certified tails']+=1
        elif isinstance(key, AddKey):
            a=key[-1]
            if isinstance(a,DeltaAdd):
                a=a.materialize(st)
                assert type(a) is s.Add
                key=tagged(AddKey,(*key[:-1],a),st)
                st['resolved keys']+=1
                st['resolved certified tails']+=1
        elif isinstance(key, AddTailKey):
            first=H.tail_start(key)
            suffix=[]
            pending=False
            for a in key[first:]:
                if isinstance(a,DeltaAdd):
                    a=a.materialize(st)
                    assert type(a) is s.Add
                    pending=True
                suffix.append(a)
            if pending:
                key=tagged(AddTailKey,(*key[:first],*suffix),st)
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
        collect(out,v,key,st)
    return out


def normalize_flat(d,st,policy):
    """Borrow the existing private map when every key is certified flat."""
    if policy in ('all','tail'):
        proved=True
        for k in d:
            typ=tag_of(k)
            if type(k) is SplitKey and typ is None:
                st['nonflat rejected before normalization']+=1
                return None
            if typ in (AddKey,AddTailKey):
                st['known nonflat maps']+=1
                return None
            if typ is not FlatKey and k:
                proved=False
        if proved:
            st['borrowed flat maps']+=1
            st['borrowed flat entries']+=len(d)
            return d
    return C.normalized(d,st)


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
            if not same_key(k,key):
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
    return E.publish(roots,first,removed,((ordinary_key(k),v) for k,v in contributions.items()),constant,
                     len(roots)-first-len(removed),st)


def merge_boundary(node, changed, d, st, shared, compared):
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
        key = canonical_product(k, st, shared)
        if key is not None and not (len(key)==1 and type(key[0]) is s.Add):
            st['certified products'] += 1
            collect(contributions,v,key,st)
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
            collect(contributions,c,key,st)

    constant = contributions.pop((),0)
    if type(source) is s.Add:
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
            key=normalized_key(key,st)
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
        a=G.raw_product(ordinary_key(k),v)
        out.append(a)
        if compared and len(k)>=WIDTH and type(a) is s.Mul:
            end=flat_count(k)+int(v!=1)
            if end>=WIDTH:
                ends[id(a)]=end
                st['wide comparison certificates']+=1
    if compared:
        J.sort_products(out,ends,st)
    else:
        out.sort(key=B.CMP)
    if constant:
        out.insert(0,s.Rational(constant))
    st['native boundary publications'] += 1
    st['native boundary changed survivors'] += len(contributions)
    return s.Add._from_args(tuple(out), is_commutative=True)


def merge_delta(node, changed, d, handoff, lazy, shared, compared):
    """Merge certified normalized contributions, without obligatory publication."""
    body, st = node.body, node.stats
    source = body.source
    if type(source) is not s.Add:
        return merge_boundary(node, changed, d, st, shared, compared)
    dflat = normalize_flat(d, st, "tail")
    if dflat is None:
        st['local normalization boundaries'] += 1
        return merge_boundary(node, changed, d, st, shared, compared)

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
    __slots__ = ('shared','compared')

    def __init__(self, node, changed, d, shared, compared):
        super().__init__(node, changed, d)
        self.shared=shared
        self.compared=compared

    def materialize(self, st):
        if self.result is MISS:
            st['resolved pending merges'] += 1
            d = resolve(self.d, st,self.shared)
            self.result = merge_delta(self.node, self.changed, d, True, False, self.shared,self.compared)
            if isinstance(self.result, Z.Contribution):
                st['resolved native contributions'] += 1
            elif type(self.result) in X.R:
                st['resolved scalar expressions'] += 1
            elif type(self.result) is not s.Add:
                st['resolved other expressions'] += 1
        else:
            st['borrowed pending results'] += 1
        return self.result


def signature(key,st,shared):
    if type(key) is SplitKey and key.tag in (AddKey,AddTailKey):
        st['borrowed signature prefix factors']+=len(key.prefix.items)
        tail=tuple(F.shape(a) for a in key.tail)
        return (key.replace_tail(tail,None,shared,st),
                any(isinstance(a,DeltaAdd) for a in key.tail))
    sig,has=J.signature(key,st)
    return (normalized_key(sig,st) if sig is not None else None),has


def pending_count(key):
    if type(key) is SplitKey and key.tag in (AddKey,AddTailKey):
        return sum(isinstance(a,DeltaAdd) for a in key.tail)
    return J.pending_count(key)


class SuffixCompare(F.Compare):
    """Identify the same shape buckets without re-scanning flat factors.

    Use exactly the F33f signature spelling; a tagged and untagged
    key may still share a bucket. All exact source-difference proofs,
    blocking, merge order and representative preference are unchanged.
    """
    def __init__(self,st,certificates,stable,slices,shared):
        super().__init__(st,certificates,stable,slices)
        self.shared=shared

    def equal_key(self,a,b,retained=False):
        if (type(a) is SplitKey and type(b) is SplitKey
                and a.tag in (AddKey,AddTailKey)
                and b.tag in (AddKey,AddTailKey)
                and len(a.prefix.items)==len(b.prefix.items)):
            if a.prefix is b.prefix or a.prefix.items==b.prefix.items:
                self.st['borrowed equality prefix factors']+=len(a.prefix.items)
                return super().equal_key(a.tail,b.tail,retained)
        return super().equal_key(a,b,retained)

    def coalesce(self,d):
        if len(d)<2:
            return
        st=self.st
        reps={}
        for k in tuple(d):
            sig,has_delta=signature(k,st,self.shared)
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
        self.shared = policy != "split-fresh"
        self.compared = policy == "split-prefix"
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
        shared,compared=self.shared,self.compared
        proof=SuffixCompare(st,self.certificates,self.stable,self.slices,shared)

        def term(node,i,t):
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
                    return v, tagged(AddKey,residual,st), hit, native
                return v, tagged(AddTailKey,residual,st), hit, native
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

def make_session(e,policy):
    if policy not in POLICIES:
        return J.make_session(e,policy)
    return Session(e,policy)


workload=J.workload


def check(e, ds, counts, policies=POLICIES):
    original=s.srepr(e)
    ref=J.Session(e,'hash')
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
            counts[p,'J structural']+=1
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
    assert counts['split-prefix','boundary posting publications']
    assert counts['split-prefix','retained exact cancellations']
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
    # Cross-spelling exact key and signature oracle. The *native*
    # digest need not equal tuple hash, but translation must make equal
    # raw tuples interchangeable, and unequal tails/prefixes distinct.
    rng=Random(3409)
    xs=s.symbols('p:96')
    trials=Counter()
    for j in range(1000):
        raw=tuple(sorted(rng.sample(xs,rng.randint(32,len(xs))),key=B.CMP))
        tail=(2+x+y,3+z+w)
        for cls,items in ((AddKey,raw+tail[:1]),(AddTailKey,raw+tail)):
            st=Counter()
            k=tagged(cls,items,st)
            untagged=normalized_key(tuple(items),st)
            arbitrary=normalized_key(tuple(items),st)
            assert type(k) is SplitKey and k.tag is cls
            assert k==untagged==arbitrary and hash(k)==hash(untagged)
            assert {k:1}[untagged]==1 and {untagged:2}[k]==2
            assert same_key(tuple(items),k) and ordinary_key(k)==tuple(items)
            sig,pending=signature(k,st,True)
            ref=normalized_key(F.skeleton(items),st)
            assert not pending and sig==ref and hash(sig)==hash(ref)
            assert sig.prefix is k.prefix
            changed=k.replace_tail(k.tail[:-1]+(s.Add(7,x,y),),cls,True,st)
            assert changed.prefix is k.prefix and changed!=k
            # Same tail and digest collision alone do not prove equality.
            other=tagged(cls,(s.Symbol('miss'),)+items[1:],st)
            try:
                other.digest=k.digest
                raise AssertionError("mutable native key")
            except AttributeError:
                pass
            object.__setattr__(other,'digest',k.digest)  # oracle only, never inserted
            assert other!=k
            trials['exact translation checks']+=1
            trials['signature reuse checks']+=1
        # A generic, partially ordered prefix can contain an Add; it
        # must not share the inherited prefix without the certificate.
        items=raw[:5]+(2+x+y,)+raw[5:]+tail
        k=normalized_key(items,Counter())
        sig,_=signature(k,Counter(),True)
        assert ordinary_key(sig)==F.skeleton(items)
        trials['uncertified signature checks']+=1
    assert counts['split','borrowed prefix hashes']
    assert counts['split-prefix','exact prefix factors skipped']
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
    print('split key oracle',dict(trials))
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
        ref=J.Session(e,'hash')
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
                    if mode in POLICIES or mode in ('d','e','memo','emit','merge','sparse','carry','all','tail','suffix','hash','both','prefix'):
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
    p.add_argument('--modes',nargs='+',default=('hash','both')+POLICIES)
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
