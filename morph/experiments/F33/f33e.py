"""F33e: multi-term child delta handoff, with deferred expression publication.

AI-assisted GPT-6.2. Standalone experiment; no change to SymPy or the
strict-vs-relaxed substitution contract.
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
import f33d as D
from f33c import MISS, conventional, normalized

POLICIES = ('eager', 'lazy', 'relay')


class DeltaAdd:
    """A certified multi-term Add: borrow the source and store just its delta.

    Default object equality/hash is an identity certificate only. Distinct
    carriers are NOT known to be mathematically unequal. Resolve surviving
    keys through the ordinary expression boundary before any such decision.
    The cached ordinary expression is a representation, not mutable math.
    """
    __slots__ = ('source', 'first', 'removed', 'incoming', 'constant',
                 'live', 'expr')

    def __init__(self, source, first, removed, incoming, constant, live):
        self.source = source
        self.first = first
        self.removed = frozenset(removed)
        self.incoming = tuple(incoming.items())
        self.constant = constant
        self.live = live
        self.expr = None

    def materialize(self, st):
        if self.expr is None:
            st['materialized child deltas'] += 1
            self.expr = publish(self.source.args, self.first, self.removed,
                                self.incoming, self.constant,
                                self.live, st)
        else:
            st['borrowed materialized deltas'] += 1
        return self.expr


class PendingMerge:
    """An unresolved receiver result, scoped to the current substitution.

    Unlike DeltaAdd, this promises neither Add shape nor nonzero value.
    The request contains only borrowed source/node, changed positions and
    provisional contributions. No projection is rerun when it is consumed.
    """
    __slots__ = ('node', 'changed', 'd', 'result')

    def __init__(self, node, changed, d):
        self.node = node
        self.changed = frozenset(changed)
        self.d = tuple(d.items())
        self.result = MISS

    def materialize(self, st):
        if self.result is MISS:
            st['resolved pending merges'] += 1
            d = resolve(self.d, st)
            self.result = merge_delta(self.node, self.changed, d, True, False)
            if isinstance(self.result, Z.Contribution):
                st['resolved native contributions'] += 1
            elif type(self.result) in X.R:
                st['resolved scalar expressions'] += 1
            elif type(self.result) is not s.Add:
                st['resolved other expressions'] += 1
        else:
            st['borrowed pending results'] += 1
        return self.result


PENDING = (DeltaAdd, PendingMerge)


def resolve(items, st):
    """Cross the ordinary-expression boundary only for surviving keys.

    Replay child handoff semantics, including scalar/zero/singleton collapse
    of an unresolved merge. Re-coalesce after conversion: distinct carriers
    and existing Exprs can describe the same mathematical factor.
    """
    out = {}
    for key, v in items:
        if any(isinstance(a, PENDING) for a in key):
            parts = []
            for a in key:
                if isinstance(a, PENDING):
                    a = a.materialize(st)
                    if isinstance(a, Z.Contribution):
                        v *= a.coefficient
                        if not v:
                            st['resolved zeros'] += 1
                            break
                        parts.extend(a.factors)
                        continue
                    if type(a) in X.R:
                        v *= X.number(a)
                        if not v:
                            st['resolved zeros'] += 1
                            break
                        continue
                parts.append(a)
            key = tuple(parts)
            st['resolved keys'] += 1
        Z.add_contribution(out, v, key, st)
    return out


def merge_delta(node, changed, d, handoff, lazy):
    """Merge certified normalized contributions, without obligatory publication."""
    body, st = node.body, node.stats
    source = body.source
    if type(source) is not s.Add:
        return conventional(source, changed, d, st)
    dflat = normalized(d, st)
    if dflat is None:
        st['local normalization boundaries'] += 1
        return conventional(source, changed, d, st)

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
    return publish(roots, first, removed, incoming.items(), constant, live, st)


def publish(roots, first, removed, incoming, constant, live, st):
    """Materialize the certified delta with the unchanged sparse merge."""
    new = [B.emit_term(k, v) for k, v in incoming]
    st['changed term publications'] += len(new)
    if not live or len(new)*8 > len(roots):
        out = [a for i, a in enumerate(roots) if i >= first and i not in removed]
        out.extend(new)
        out.sort(key=B.CMP)
        st['dense publications'] += 1
        st['dense sort entries'] += len(out)
    else:
        new.sort(key=B.CMP)
        inserts = defaultdict(list)
        for a in new:
            lo, hi = first, len(roots)
            while lo < hi:
                mid = (lo + hi)//2
                st['binary comparisons'] += 1
                if Basic.compare(roots[mid], a) < 0:
                    lo = mid+1
                else:
                    hi = mid
            inserts[lo].append(a)
        out = []
        pos = first
        for i in sorted(removed | inserts.keys()):
            if pos < i:
                out.extend(roots[pos:i])
                st['borrowed slices'] += 1
                st['borrowed terms'] += i-pos
            out.extend(inserts.get(i, ()))
            pos = i + int(i in removed)
        if pos < len(roots):
            out.extend(roots[pos:])
            st['borrowed slices'] += 1
            st['borrowed terms'] += len(roots)-pos
        st['sparse publications'] += 1
    if constant:
        out.insert(0, s.Rational(constant))
    st['merge publications'] += 1
    return s.Add._from_args(tuple(out), is_commutative=True)


class Session(D.Session):
    def __init__(self, source, policy, stats=None):
        assert policy in POLICIES
        super().__init__(source, 'meet', stats)
        self.lazy = policy != 'eager'
        self.relay = policy == 'relay'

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
    if policy == 'd':
        return D.Session(e, 'meet')
    return Session(e, policy)


def check(e, ds, counts, policies=POLICIES):
    original = s.srepr(e)
    ref = D.Session(e, 'meet')
    sessions = [(p, Session(e, p)) for p in policies]
    for d in ds:
        clear_cache()
        want = e.subs(d)
        target = ref.run(d)
        for p, ss in sessions:
            before = ss.stats['partial']
            got = ss.run(d)
            partial = ss.stats['partial'] != before
            assert _aresame(got, target), (p, e, d, got, target)
            counts[p,'D structural'] += 1
            if _aresame(got, want):
                counts[p,'subs structural'] += 1
            else:
                assert partial and Z.poly_equal(got, want), (p,e,d,got,want)
                counts[p,'subs exactly equivalent'] += 1
        assert s.srepr(e) == original
    for p, ss in sessions:
        counts.update({(p,k):v for k,v in ss.stats.items()})


def verify(seed, n):
    rng = Random(seed)
    xs = s.symbols('x:12')
    vs = [0, 1, -1, 2, -2, s.Rational(1,3), s.Rational(-2,3)]
    st = Counter()
    for j in range(n):
        k = j % 11
        if k == 0:
            e = X.random_poly(rng,xs,rng.randint(2,12))
        elif k == 1:
            a,z=xs[:2]
            e=z*s.Add(*(rng.choice(vs)*x+rng.choice(vs)*a*x for x in xs[2:]))
        elif k == 2:
            req,res=xs[:4],xs[4:]
            e=s.Add(*(X.random_poly(rng,req,4)*X.random_poly(rng,res,1)
                      for _ in range(4)))
        elif k == 3:
            a,b,c,u,v,w,x,y,z,t=xs[:10]
            e=(a+1)*(b+c*(a+1))*(1+u*v)+w*(a+b)+z*(x+y)
        elif k == 4:
            poly=X.random_poly(rng,xs[:5],4)+1
            e=X.random_poly(rng,xs[5:],3)*poly+xs[0]*poly
        else:
            a,b,c,d,u,v=xs[:6]
            p=X.random_poly(rng,xs[6:],rng.randint(2,6)) + 3
            if k == 5:
                child=p+a*xs[6]
                e=u*b*child+u*c*child+v
            elif k == 6:
                e=u*(p+a*xs[6])-u*(p+b*xs[6])+v
            elif k == 7:
                e=u*(p+a*xs[6])*(b+c)+v
            elif k == 8:
                middle=u*(p+a*xs[6])+v
                e=b*d*middle+c*d*middle+xs[-1]
            elif k == 9:
                middle=u*(p+a*xs[6])-u*(p+b*xs[6])+v
                e=d*middle+xs[-1]
            else:
                middle=u*(p+a*xs[6])+v
                e=d*(middle*(b+c)+xs[6])+xs[-1]
        ds=[]
        if k >= 5:
            a,b,c,d,u,v=xs[:6]
            ds += [{a:1,b:1,c:-1}, {a:-1,b:-1,c:1}, {a:0,b:0,c:0}]
        for _ in range(3):
            keys=rng.sample(xs,rng.randint(1,len(xs)))
            ds.extend({x:rng.choice(vs) for x in keys} for _ in range(2))
        ds.append(ds[0])
        check(e,ds,st)
    print('verify',seed,n,dict(st),flush=True)


def audit():
    a,b,c,x,y,z,u,v,w=s.symbols('a b c x y z u v w')
    st=Counter()
    q=x+a*x+y
    for e in (z*q,z*(x-a*x+y),z*(x-a*x+b*y),z*(1+a*x),
              u*(x+a*x+b*y+c),x*(y+a*y+b*z),(x+1)*(a*x+y),
              a*x+x+y,(a+1)*(b+c*(a+1))*(1+x*y),x*(a+b)+y*(a+b),
              (a*x+b)*(c+y)+z,x/y,s.Add(x,x,evaluate=False),
              s.Integral(x+y,(x,0,1)),s.sqrt(x)+y,
              b*z*q+c*z*q+w, z*(x+a*x+y)-z*(x+b*x+y)+w,
              q*z-z*(2*x+y)+w,(x+a*x+y)*(b+c)*z+w,
              (x+a*x+y)*(x+b*x+y)+w,
              (u*(x+a*x+y)+v*(x+a*x+y))*w+z,
              (x+a*x+y)*z+(y+b*y+x)*z,
              b*w*(u*q+v)+c*w*(u*q+v)+z,
              w*(u*q-u*(2*x+y)+v)+z,
              w*(u*q-u*(2*x+y))+z,
              w*(u*q-u*(2*x+y)+1)+z,
              w*(u*q-u*(2*x+y)+b*x)+z,
              w*(u*q-u*(2*x+y)+v)*q+z):
        check(e,[{a:-1},{a:1,b:0},{a:0,b:0,c:0},{b:0,c:-1},
                 {a:1,b:1,c:-1},{a:1,b:1,c:1},
                 {x:0,y:0,a:1,b:1,c:2,z:0},{a:-1,b:0,c:0}],st)
    for p in POLICIES:
        e=z*(x+a*x+b*y);ss=Session(e,p);d={a:-1}
        assert Z.poly_equal(ss.run(d),e.subs(d))
        for ctx in (s.evaluate(False),distribute(False)):
            with ctx: assert _aresame(ss.run(d),e.subs(d))
        for mapping,kw in (({a:s.oo},{}),({a:x},{}),({a:1},{'simultaneous':True}),
                           ([(a,1)],{}),({},{})):
            assert _aresame(ss.run(mapping,**kw),e.subs(mapping,**kw))
        registry=Basic._constructor_postprocessor_mapping
        registry[s.Symbol]={'Add':[lambda a:a]}
        try: assert _aresame(ss.run(d),e.subs(d))
        finally: del registry[s.Symbol];clear_cache()
        assert ss.stats['fallback']==8

    # Explicit nonpublication and reconciliation controls.
    e=b*z*q+c*z*q+w
    ss=Session(e,'lazy')
    assert _aresame(ss.run({a:1,b:1,c:-1}),w)
    assert ss.stats['deferred child deltas']==1
    assert ss.stats['unmaterialized child deltas']==1
    assert ss.stats['materialized child deltas']==0
    print('shared cancellation',dict(ss.stats))
    for e,d in ((z*(x+a*x+y)-z*(x+b*x+y)+w,{a:1,b:1}),
                (z*(x+a*x+y)-z*(2*x+y)+w,{a:1}),
                ((x+a*x+y)*(x+b*x+y)+w,{a:1,b:1})):
        ss=Session(e,'lazy')
        assert _aresame(ss.run(d),D.Session(e,'meet').run(d))
        assert ss.stats['materialized child deltas']>0
        print('reconciliation',str(e),dict(ss.stats))
    # A parent that has not decided its resulting type can itself be
    # consumed or discarded by an ancestor without an ordinary Add.
    middle=u*q+v
    e=b*w*middle+c*w*middle+z
    for p in POLICIES:
        ss=Session(e,p)
        assert _aresame(ss.run({a:1,b:1,c:-1}),z)
        if p=='relay':
            assert ss.stats['unmaterialized child deltas']==1
            assert ss.stats['unresolved pending merges']==1
            assert ss.stats['materialized child deltas']==0
        print('transitive cancellation',p,dict(ss.stats))
    for middle,d in (
            (u*q-u*(2*x+y),{a:1}),
            (u*q-u*(2*x+y)+1,{a:1}),
            (u*q-u*(2*x+y)+v,{a:1}),
            (u*q-u*(2*x+y)+b*x,{a:1,b:2})):
        e=w*middle+z
        ss=Session(e,'relay')
        assert _aresame(ss.run(d),D.Session(e,'meet').run(d))
        assert ss.stats['resolved pending merges']>0
        print('resolved pending collapse',str(e),dict(ss.stats))
    for label in ('late-zero/5/3', 'relay-deep/5/3'):
        e, ds = workload(label)
        ss = Session(e,'relay')
        ref = D.Session(e,'meet')
        for d in ds:
            assert _aresame(ss.run(d),ref.run(d))
        assert ss.stats['unmaterialized child deltas']==len(ds)
        assert ss.stats['materialized child deltas']==0
        if label.startswith('relay-deep'):
            assert ss.stats['unresolved pending merges']==5*len(ds)
        print('deferred discard',label,dict(ss.stats))
    print('audit',dict(st),flush=True)


def workload(label):
    if label.startswith(('cancel/','independent/','retained-equal/','late-zero/',
                         'survive/','mixed/','relay-cancel/','relay-survive/',
                         'relay-deep/','relay-mixed/')):
        kind,size,count=label.split('/')
        n,c=int(size),int(count)
        xs=s.symbols('x:'+str(n))
        aa=s.symbols('a:'+str(n))
        bb=s.symbols('b:'+str(n))
        u,v,b,h,k=s.symbols('u v b h k')
        p=s.Add(*(x+a*x for x,a in zip(xs,aa)),s.Integer(2))
        if kind=='independent':
            q=s.Add(*(x+a*x for x,a in zip(xs,bb)),s.Integer(2))
            e=u*p-u*q+v
            # Different bodies converge without requiring every variable.
            ds=[dict.fromkeys(aa+bb,s.S.Zero) | {aa[i%n]:s.S.One,bb[i%n]:s.S.One}
                for i in range(c)]
        elif kind=='retained-equal':
            q=s.Add(*(x for x in xs),s.Integer(2))
            e=u*p-u*q+v
            ds=[dict.fromkeys(aa,s.S.Zero) for _ in range(c)]
        elif kind=='late-zero':
            # Basic.compare orders Adds by arity; use a larger second
            # factor so the first child's result is computed before zero.
            zz=s.symbols('q:'+str(2*n+2))
            q=s.Add(*zz)
            e=u*p*q+v
            ds=[dict.fromkeys(zz,s.S.Zero)|{aa[i%n]:s.S.One}
                for i in range(c)]
        else:
            if kind.startswith('relay-'):
                middle=u*p+v
                if kind=='relay-deep':
                    for g,j in zip(s.symbols('g:4'),s.symbols('j:4')):
                        middle=g*middle+j
                e=b*k*middle+h*k*middle+s.Symbol('w')
            else:
                e=b*u*p+h*u*p+v
            ds=[{aa[i%n]:s.S.One,b:s.S.One,
                 h:s.S.NegativeOne if kind in ('cancel','relay-cancel','relay-deep')
                 or kind in ('mixed','relay-mixed') and i%2==0
                 else s.S.One} for i in range(c)]
        return e,ds
    return D.workload(label)


def bench(reps,labels,modes,warm):
    for label in labels:
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        ref=D.Session(e,'meet')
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
                    if mode in POLICIES or mode=='d':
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
    p.add_argument('--seed',type=int,default=3351)
    p.add_argument('--n',type=int,default=400)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('d',)+POLICIES)
    p.add_argument('--select',nargs='+',default=['reported/partial/12','partial/factored',
        'tiny/60/2/12','tiny/60/6/12','nested/500/12',
        'nested-shared/500/12','nested-dense/100/12',
        'cancel/500/12','survive/500/12','mixed/500/12',
        'independent/40/6','retained-equal/40/6','late-zero/40/6',
        'relay-cancel/500/12','relay-survive/500/12','relay-deep/500/12',
        'relay-mixed/500/12'])
    args=p.parse_args()
    print(sys.version,s.__version__,s.__file__,flush=True)
    if args.command=='audit':audit()
    elif args.command=='verify':verify(args.seed,args.n)
    elif args.command=='memory':memory(args.select,args.modes,args.reps)
    else:bench(args.reps,args.select,tuple(args.modes),args.warm)
