"""F33f: exact structural Add equality from borrowed sources and term edits.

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
import f33d as D
import f33e as E
from f33e import DeltaAdd, PendingMerge, PENDING, MISS, merge_delta, resolve

POLICIES = ('direct', 'slice', 'memo', 'retain')
ADD = object()


def is_add(a):
    return isinstance(a, DeltaAdd) or type(a) is s.Add


def shape(a):
    if isinstance(a, DeltaAdd):
        return ADD, a.live+len(a.incoming), a.constant
    args = a.args
    first = int(type(args[0]) in X.R)
    return ADD, len(args)-first, X.number(args[0]) if first else 0


def skeleton(key):
    return tuple(shape(a) if is_add(a) else a for a in key)


def source_info(a):
    if isinstance(a, DeltaAdd):
        return a.source, a.first
    return a, int(type(a.args[0]) in X.R)


def entry(term):
    """A canonical nonconstant term's exact coefficient and factor tuple."""
    if type(term) is s.Mul:
        args = term.args
        if type(args[0]) in X.R:
            return X.number(args[0]), args[1:]
        return 1, args
    return 1, (term,)


def toggle(items, item):
    if item in items:
        items.remove(item)
    else:
        items.add(item)


def edits(a):
    """Symmetric difference between source and result, excluding constant.

    Both are canonical sums with distinct exact nonconstant terms. Hence
    removing/replacing one entry is XOR, not polynomial expansion.
    """
    changes = set()
    for i in a.removed:
        assert i >= a.first
        toggle(changes, entry(a.source.args[i]))
    for k,v in a.incoming:
        toggle(changes, (v,k))
    return frozenset(changes)


def prove_difference(left, li, right, ri, want, st):
    """Check source symmetric difference against sparse requested edits.

    Merge-walk borrowed sorted args. Only unequal terms need signatures.
    Since each source's terms are unique, every unmatched signature occurs
    once in their symmetric difference. A missing signature rejects early.
    """
    la, ra = left.args, right.args
    visits = 0
    remaining = set(want)
    i, j = li, ri
    ok = False
    while i<len(la) or j<len(ra):
        visits += 1
        if i == len(la):
            term = ra[j]
            j += 1
        elif j == len(ra):
            term = la[i]
            i += 1
        else:
            a,b = la[i],ra[j]
            if a is b or a == b:
                i += 1
                j += 1
                continue
            cmp = Basic.compare(a,b)
            if cmp < 0:
                term = a
                i += 1
            elif cmp > 0:
                term = b
                j += 1
            else:
                # No proof if ordering cannot distinguish unequal terms.
                st['ordering ambiguity'] += 1
                break
        key=entry(term)
        if key not in remaining:
            st['early difference rejects'] += 1
            break
        remaining.remove(key)
    else:
        ok = not remaining
    st['source walk visits'] += visits
    st['matched discrepancy entries'] += len(want)-len(remaining)
    return ok


def same_incoming(a,b):
    a = a.incoming if isinstance(a,DeltaAdd) else ()
    b = b.incoming if isinstance(b,DeltaAdd) else ()
    return a==b or len(a)==len(b) and frozenset(a)==frozenset(b)


def kept_runs(a, source, first):
    pos=first
    for i in sorted(a.removed) if isinstance(a,DeltaAdd) else ():
        if pos<i:
            yield pos,i
        pos=i+1
    if pos<len(source.args):
        yield pos,len(source.args)


def equal_slices(a,b,left,li,right,ri,st):
    """Exact retained sequences after removing identical incoming sets.

    Compare aligned runs as tuple slices (temporary reference copies, no
    expression construction or term signatures for the common terms).
    Caller has proved equal constant, final count and incoming sets.
    """
    st['slice trials']+=1
    la,ra=left.args,right.args
    ar,br=iter(kept_runs(a,left,li)),iter(kept_runs(b,right,ri))
    lr,rr=next(ar,None),next(br,None)
    runs=entries=copied=0
    ok=True
    while lr is not None and rr is not None:
        i,ie=lr
        j,je=rr
        n=min(ie-i,je-j)
        runs+=1
        entries+=n
        if la is not ra or i!=j:
            copied+=2*n
            if la[i:i+n]!=ra[j:j+n]:
                ok=False
                break
        lr=next(ar,None) if i+n==ie else (i+n,ie)
        rr=next(br,None) if j+n==je else (j+n,je)
    st['slice comparisons']+=runs
    st['slice terms bound']+=entries
    st['slice references bound']+=copied
    return ok and lr is None and rr is None


class Compare:
    """Per-map equality requests; optionally retain sparse source certificates.

    A source certificate is exact (a frozenset of full term entries), never
    a digest. Store on successful proof, at most one partner per stable
    source and no more entries than the smaller original body. Unproved
    candidate matches pass through the existing ordinary result boundary.
    """
    def __init__(self, st, certificates, stable, slices=False):
        self.st = st
        self.certificates = certificates
        self.stable = stable
        self.edits = {}
        self.slices = slices

    def changes(self, a):
        if not isinstance(a, DeltaAdd):
            return frozenset()
        if a not in self.edits:
            self.edits[a] = edits(a)
            self.st['edit acquisitions'] += 1
            self.st['edit entries'] += len(self.edits[a])
        return self.edits[a]

    def equal_add(self, a, b, retained=False):
        st = self.st
        st['Add equality queries'] += 1
        if shape(a)!=shape(b):
            st['shape rejects'] += 1
            return False
        left,li = source_info(a)
        right,ri = source_info(b)
        want = self.changes(a) ^ self.changes(b)
        if left is right:
            st['same source proofs'] += 1
            ok = not want
        else:
            # Both spellings are stable if they are original acquired
            # sources, including the ordinary source of a retained term.
            l,r = id(left),id(right)
            if l>r:
                l,r = r,l
            stable = (id(left) in self.stable and id(right) in self.stable
                      or retained and isinstance(a, DeltaAdd))
            cert = self.certificates.get(l) if stable and self.certificates is not None else None
            if cert is not None and cert[0]==r:
                st['borrowed source certificates'] += 1
                ok = cert[1]==want
            else:
                if self.slices and same_incoming(a,b):
                    ok=equal_slices(a,b,left,li,right,ri,st)
                else:
                    st['source walks'] += 1
                    ok = prove_difference(left,li,right,ri,want,st)
                if ok and stable and self.certificates is not None:
                    # Cap each retained record by the smaller source, and
                    # replace rather than accumulating other partners.
                    if len(want)<=min(len(left.args)-li,len(right.args)-ri):
                        self.certificates[l] = r,want
                        st['source certificate builds'] += 1
                        st['source certificate entries'] += len(want)
        st['proved Add equal' if ok else 'Add proof misses'] += 1
        return ok

    def equal_key(self, a, b, retained=False):
        """Exact tuple equality only, not Mul normalization."""
        self.st['key equality queries'] += 1
        for x,y in zip(a,b,strict=True):
            if x is y:
                continue
            if isinstance(x, DeltaAdd) or isinstance(y, DeltaAdd):
                if not is_add(x) or not is_add(y) or not self.equal_add(x,y,retained):
                    return False
            elif x!=y:
                return False
        return True

    def coalesce(self, d):
        """Coalesce within a coarse bucket until its first unsuccessful proof."""
        if len(d)<2:
            return
        st = self.st
        reps = {}
        for k in tuple(d):
            has_delta = any(isinstance(a, DeltaAdd) for a in k)
            if not has_delta and not any(type(a) is s.Add for a in k):
                continue
            sig = skeleton(k)
            other = reps.get(sig)
            if other is None:
                reps[sig] = k
                continue
            if other is MISS:
                st['skipped shape requests']+=1
                continue
            if not has_delta and not any(isinstance(a,DeltaAdd) for a in other):
                continue
            if not self.equal_key(k,other):
                # Do not spend more on this ambiguous bucket. The ordinary
                # merge still sees all distinct keys, even if another pair
                # would have been provable.
                st['blocked shape groups']+=1
                reps[sig]=MISS
                continue
            st['native key merges'] += 1
            value = d.pop(k)+d.pop(other)
            if not value:
                reps.pop(sig)
                st['native key cancellations'] += 1
                continue
            # Prefer an already ordinary factor tuple if it is available.
            chosen = min((other,k),key=lambda q:sum(isinstance(a,PENDING) for a in q))
            d[chosen] = value
            reps[sig] = chosen

    def retained(self, node, changed, d):
        """Try an equal retained key via its rarest ordinary outer factor.

        Postings already exist. No witness (or unsuccessful proof) means
        the ordinary normalization boundary handles the case as before.
        """
        st = self.st
        body = node.body
        if type(body.source) is not s.Add or len(changed)==len(body.terms):
            return
        candidates={}
        for k in tuple(d):
            if k not in d or not any(isinstance(a,DeltaAdd) for a in k):
                continue
            if any(isinstance(a,PendingMerge) for a in k):
                continue
            smallest = None
            for a in k:
                b = a.base if type(a) is s.Pow else a
                if X.plain(b):
                    pos = node.index.get(b,())
                    if smallest is None or len(pos)<len(smallest):
                        smallest=pos
                    if not pos:
                        break
            if not smallest:
                continue
            ident=id(smallest)
            if ident not in candidates:
                candidates[ident]=tuple(i for i in smallest if i not in changed
                                        and body.terms[i].sums)
                st['retained posting filter visits']+=len(smallest)
            if not candidates[ident]:
                continue
            sig = skeleton(k)
            for i in candidates[ident]:
                st['retained key candidate visits'] += 1
                if i in changed:
                    continue
                v,key=entry(body.terms[i].source)
                if len(key)!=len(k) or skeleton(key)!=sig:
                    continue
                if self.equal_key(k,key,True):
                    st['native retained matches'] += 1
                    value=d.pop(k)+v
                    changed.add(i)
                    if not value:
                        st['native retained cancellations'] += 1
                    Z.add_contribution(d,value,key,st)
                # One exact attempt per incoming key. Ordinary merge is
                # still complete if this representative is not equal.
                break


class Session(D.Session):
    def __init__(self, source, policy, stats=None):
        assert policy in POLICIES
        super().__init__(source, 'meet', stats)
        self.lazy = self.relay = True
        self.retain = policy == 'retain'
        self.certificates = {} if policy in ('memo','retain') else None
        self.slices = policy!='direct'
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
        proof = Compare(st, self.certificates, self.stable, self.slices)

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
                    if isinstance(n, PENDING):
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
                if self.retain:
                    proof.retained(node, changed, d)
                if self.relay and nested and any(
                        isinstance(a, PENDING) for key in d for a in key):
                    st['pending merges'] += 1
                    return PendingMerge(node, changed, d), True
                d = resolve(d.items(), st)
            return merge_delta(node, changed, d, nested, self.lazy), True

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


def make_session(e, policy):
    if policy=='e':
        return E.Session(e,'relay')
    if policy=='d':
        return D.Session(e,'meet')
    return Session(e,policy)


def check(e, ds, counts, policies=POLICIES):
    original=s.srepr(e)
    ref=E.Session(e,'relay')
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
            counts[p,'E structural']+=1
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
    p=x+y+z+2
    q=p+a*x
    cases=(u*q-u*(p+b*x)+v, u*q-u*p+v, u*b*p-u*c*q+v,
           u*q+u*(p+b*x)+v, u*q-u*(p+b*y)+v,
           u*(p+a*x)-u*(p+a*y)+v, u*(p+a*x)-u*(p+b*x+1)+v,
           u*(p+a*x)-u*(p+b*x-y)+v,
           u*(p+a*x)*(p+b*y)-u*(p+c*x)*(p+a*y)+v,
           u*(x+a*x-y)-u*(x+b*x-y)+v,
           u*(x+a*x+y)-u*(x+b*x+y)+v,
           u*(q*w+y)-u*((p+b*x)*w+y)+v,
           w*(u*q-u*(p+b*x)+v)+z,
           w*(u*q-u*p)+z, w*(u*q-u*p+1)+z,
           w*(u*q-u*p+b*x)+z, (u*q-u*p+v)*(b+c)+z,
           q*(b+c)+w, x/y,s.Add(x,x,evaluate=False),
           s.Integral(x+y,(x,0,1)), s.sqrt(x)+y,
           u*(2*x+y+a*z+2)-u*(x+b*x+y+z+2)+v,
           w*(x+y+1+a*u*(y+z))-w*(x+y+1+b*u*(y+z))+v)
    ds=[{a:0,b:0,c:0},{a:1,b:1,c:1},{a:-1,b:1,c:-1},
        {a:s.Rational(2,3),b:s.Rational(2,3),c:2},{a:0,b:1,c:1},
        {a:1,b:0,c:1},{a:0},{b:0},{a:1,b:1,c:1,x:0,y:0,z:0},
        {a:1,b:1,c:1}]
    st=Counter()
    for e in cases:
        check(e,ds,st)
    for mode in POLICIES:
        e=u*q-u*(p+b*x)+v;ss=Session(e,mode)
        assert _aresame(ss.run({a:1,b:1}),v)
        assert ss.stats['native key cancellations']==1
        assert ss.stats['unmaterialized child deltas']==2
        for d in ({a:2,b:3},{a:2,b:2},{a:0,b:0},{a:-1,b:-1}):
            assert _aresame(ss.run(d),E.Session(e,'relay').run(d))
        if mode in ('memo','retain'):
            assert ss.stats['source certificate builds']==1
            assert ss.stats['borrowed source certificates']==4
        assert ss.stats['Add proof misses']==1
        print('pair proof',mode,dict(ss.stats),flush=True)
        # Different incoming sets, same final body (incoming on one side
        # equals retained on the other), requires a discrepancy walk.
        e=u*(2*x+y+a*z+2)-u*(x+b*x+y+z+2)+v
        ss=Session(e,mode)
        assert _aresame(ss.run({a:1,b:1}),v)
        assert ss.stats['source walks']==1
        assert ss.stats['native key cancellations']==1
        assert ss.stats['unmaterialized child deltas']==2
        print('cross edit proof',mode,dict(ss.stats),flush=True)
        e=u*q-u*p+v;ss=Session(e,mode)
        for _ in range(3):
            assert _aresame(ss.run({a:0}),v)
        if mode=='retain':
            assert ss.stats['native retained cancellations']==3
            assert ss.stats['unmaterialized child deltas']==3
            assert ss.stats['borrowed source certificates']==2
        print('retained proof',mode,dict(ss.stats),flush=True)
        # Hint, unsafe data and postprocessor fallbacks.
        e=u*q;ss=Session(e,mode);d={a:1}
        assert _aresame(ss.run(d),e.subs(d))
        for ctx in (s.evaluate(False),distribute(False)):
            with ctx: assert _aresame(ss.run(d),e.subs(d))
        for m,kw in (({a:s.oo},{}),({a:x},{}),({a:1},{'simultaneous':True}),
                     ([(a,1)],{}),({},{})):
            assert _aresame(ss.run(m,**kw),e.subs(m,**kw))
        registry=Basic._constructor_postprocessor_mapping
        registry[s.Symbol]={'Add':[lambda a:a]}
        try: assert _aresame(ss.run(d),e.subs(d))
        finally: del registry[s.Symbol];clear_cache()
        assert ss.stats['fallback']==8
    # Direct proof oracle: produce synthetic certified deltas from real
    # canonical flat sums; compare positive and negative against ordinary
    # expression equality independently of parent's grouping.
    rng=Random(3360)
    xs=s.symbols('x:12')
    count=Counter()
    for i in range(250):
        base=2+s.Add(*xs)
        srcs=(base+a*xs[0]+b*xs[1],base+c*xs[0]+z*xs[1])
        ns=(Y.acquire(srcs[0],Counter()),Y.acquire(srcs[1],Counter()))
        nodes=[D.Node(n,Counter(),'meet') for n in ns]
        vals=[(rng.randint(-2,3),rng.randint(-2,3)) for _ in range(2)]
        if i%2==0: vals[1]=vals[0]
        children=[]
        for node,(t0,t1),(v0,v1) in zip(nodes,((a,b),(c,z)),vals,strict=True):
            pos=node.project(frozenset((t0,t1)))
            incoming={}
            for j in pos:
                t=node.body.terms[j]
                vv=t.coefficient
                rem=[]
                for sym,power,expr in t.factors:
                    if sym==t0: vv*=v0**power
                    elif sym==t1: vv*=v1**power
                    else: rem.append(expr)
                Z.add_contribution(incoming,vv,tuple(rem),node.stats)
            child=merge_delta(node,set(pos),incoming,True,True)
            assert isinstance(child,DeltaAdd)
            children.append(child)
        st0=Counter();proof=Compare(st0,{},set(map(id,srcs)),True)
        first,second=children
        # Test two DeltaAdds, two ordinary vs delta spellings, and repeat.
        l,r=first.materialize(Counter()),second.materialize(Counter())
        for x0,x1 in ((first,second),(first,r),(l,second),(second,first)):
            got=proof.equal_add(x0,x1)
            assert got==(l==r),(l,r,got)
            count['proof oracle checks']+=1
            count['equal' if got else 'unequal']+=1
    print('proof oracle',dict(count))
    print('audit',dict(st),flush=True)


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


def workload(label):
    if label.startswith(('pair/','pair-mixed/','pair-different/','pair-survive/','pair-cross/',
                         'retain-sparse/','pair-ordinary/','shape-collision/')):
        kind,size,count=label.split('/')
        n,c=int(size),int(count)
        xx=s.symbols('x:'+str(n));aa=s.symbols('a:'+str(n))
        a,b,h,k,u,v,w=s.symbols('a b h k u v w')
        base=2+s.Add(*(x+t*x for x,t in zip(xx,aa)))
        if kind=='shape-collision':
            # All children have the same arity, constant, outer factor,
            # and no equality. Same coarse bucket is not a proof.
            zz=s.symbols('z:'+str(n))
            e=s.Add(*(u*(1+xx[i]+aa[i]*zz[i]) for i in range(n)))+v
            ds=[{t:s.Integer(1+i%2) for t in aa} for i in range(c)]
        elif kind=='pair-cross':
            e=u*(base+2*h+a*k)-u*(base+h+b*h+k)+v
            ds=[{a:s.S.One,b:s.S.One,aa[i%n]:s.Integer(i%3-1)}
                for i in range(c)]
        elif kind=='retain-sparse':
            e=u*(base+a*xx[0])-u*base+v
            ds=[{a:s.S.Zero,s.Symbol('miss'+str(i)):s.S.One} for i in range(c)]
        elif kind=='pair-ordinary':
            e=u*h*base-u*k*(base+a*xx[0])+v
            ds=[{a:s.S.Zero,h:s.S.One,k:s.S.One,s.Symbol('miss'+str(i)):s.S.One}
                for i in range(c)]
        else:
            q=base+b*xx[0]
            if kind=='pair-different':
                q=q+w*xx[-1]
                p=base+a*xx[0]+h*xx[-1]
            else:
                p=base+a*xx[0]
            e=u*p+(u if kind=='pair-survive' else -u)*q+v
            ds=[{a:s.Integer(1+i%3),b:s.Integer(2+i%3 if kind=='pair-mixed' and i%2 else 1+i%3),
                 aa[i%n]:s.Integer(i%3-1)} for i in range(c)]
        return e,ds
    return E.workload(label)

def bench(reps,labels,modes,warm):
    for label in labels:
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        ref=E.Session(e,'relay')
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
                    if mode in POLICIES or mode in ('d','e'):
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
    p.add_argument('command',choices=('audit','verify','bench','memory'))
    p.add_argument('--seed',type=int,default=3361)
    p.add_argument('--n',type=int,default=400)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('e',)+POLICIES)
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
    else:bench(args.reps,args.select,tuple(args.modes),args.warm)
