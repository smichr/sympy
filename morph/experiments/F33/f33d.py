"""F33d: economize on local projection and retained-key lookup.

AI-assisted GPT-6.2. Experimental child receivers, exact F33c merge kernel.
No production SymPy changes; strict vs experimental relaxed policy unchanged.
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
from f33c import MISS, conventional, merge_delta

POLICIES = ('global', 'meet', 'scan', 'small8', 'small32', 'defer')


class Node(C.Node):
    """Projection and collision lookup alternatives, not new math rules."""
    def __init__(self, body, stats, policy):
        super().__init__(body, stats)
        self.policy = policy
        self.global_keys = None
        self.work = 0
        n = len(body.terms)
        limit = {'small8': 8, 'small32': 32}.get(policy)
        consider_scan = (policy in ('scan', 'defer')
                         or limit is not None and n <= limit)
        self.direct = consider_scan and not any(t.sums for t in body.terms)
        if self.direct:
            stats['direct nodes'] += 1

    def promote(self):
        if self.direct and self.policy == 'defer' and self.work >= 2*len(self.body.terms):
            self.ensure_postings()
            self.direct = False
            self.stats['projection promotions'] += 1

    def project(self, keys):
        st = self.stats
        if keys == self.global_keys:
            st['borrowed global views'] += 1
            return self.affected
        self.global_keys = keys
        self.promote()
        hits = set()
        if self.direct:
            # All terms are certified leaf terms, so no hidden child support.
            for i, term in enumerate(self.body.terms):
                for b, _, _ in term.factors:
                    if b in keys:
                        hits.add(i)
                        break
            n = len(self.body.terms)
            self.work += n
            st['projection scan visits'] += n
            self.keys = keys
        else:
            self.ensure_postings()
            index = self.index
            if self.policy == 'global':
                # Same mathematical work as C.Node with counters aggregated
                # per projection rather than updated inside each key probe.
                local_keys = keys
            else:
                if len(index) < len(keys):
                    local_keys = keys.intersection(index)
                else:
                    local_keys = frozenset(k for k in keys if k in index)
                st['intersection probes bound'] += min(len(index), len(keys))
                if self.keys == local_keys:
                    st['borrowed local views'] += 1
                    return self.affected
            count = 0
            for k in local_keys:
                positions = index.get(k, ())
                count += len(positions)
                hits.update(positions)
            st['projection key lookups'] += len(local_keys)
            st['postings read'] += count
            self.keys = local_keys
        self.affected = frozenset(hits)
        self.memo.clear()
        st['node views'] += 1
        return self.affected

    def lookup(self, key):
        if not self.direct:
            return super().lookup(key)
        st = self.stats
        if key in self.memo:
            st['lookups'] += 1
            st['memo hits'] += 1
            return self.memo[key]
        self.promote()
        if not self.direct:
            return super().lookup(key)
        st['lookups'] += 1
        pos = None
        visits = 0
        for i, t in enumerate(self.body.terms):
            visits += 1
            if len(t.factors) == len(key) and all(
                    a == entry[2] for a, entry in zip(key, t.factors)):
                pos = i
                break
        self.work += visits
        st['direct candidate visits'] += visits
        self.memo[key] = pos
        st['memo entries'] += 1
        return pos


class Session(C.Session):
    def __init__(self, source, policy, stats=None):
        super().__init__(source, 'handoff', stats)
        assert policy in POLICIES
        self.policy = policy

    def new_node(self, body):
        return Node(body, self.stats, self.policy)

    def node(self, terms, source):
        ident = id(terms)
        if ident not in self.nodes:
            self.nodes[ident] = self.new_node(Y.Body(source, terms, frozenset()))
            self.stats['nested nodes'] += 1
        return self.nodes[ident]

    # The F33c run method is retained verbatim except for the root node
    # factory. The imported merge_delta/conventional functions are unchanged.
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
            for b, p, a in t.factors:
                n = vals.get(b, MISS)
                if n is MISS:
                    residual.append(a)
                else:
                    hit = True
                    if not n:
                        st['zero short circuits'] += 1
                        return 0, (), True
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
                        return 0, (), True
                    v *= n.coefficient
                    residual.extend(n.factors)
                elif type(n) in X.R:
                    k = X.number(n)
                    if not k:
                        st['zero short circuits'] += 1
                        return 0, (), True
                    v *= k
                else:
                    residual.append(n)
            return v, tuple(residual), hit

        def sum_node(node, nested):
            positions = node.project(keys)
            if not positions:
                st['node misses'] += 1
                return node.body.source, False
            d = {}
            changed = set()
            for i in sorted(positions):
                st['term visits'] += 1
                v, key, hit = term(node.body.terms[i])
                if hit:
                    changed.add(i)
                    Z.add_contribution(d, v, key, st)
            if not changed:
                return node.body.source, False
            if nested:
                st['nested changes'] += 1
            if self.mode == 'project':
                return conventional(node.body.source, changed, d, st), True
            return merge_delta(node, changed, d, nested and self.mode == 'handoff'), True

        return sum_node(self.root, False)[0]



def make_session(e, policy):
    if policy == 'c':
        return C.Session(e, 'handoff')
    if policy == 'z':
        return Z.Session(e, True)
    return Session(e, policy)


def check(e, ds, counts, policies=POLICIES):
    original = s.srepr(e)
    ref = C.Session(e, 'handoff')
    sessions = [(p, Session(e, p)) for p in policies]
    for d in ds:
        clear_cache()
        want = e.subs(d)
        target = ref.run(d)
        for p, ss in sessions:
            before = ss.stats['partial']
            got = ss.run(d)
            partial = ss.stats['partial'] != before
            # Projection choice must never alter the F33c result structure.
            assert _aresame(got, target), (p, e, d, got, target)
            counts[p,'C structural'] += 1
            if _aresame(got, want):
                counts[p,'subs structural'] += 1
            else:
                assert partial and Z.poly_equal(got, want), (p,e,d,got,want)
                counts[p,'subs exactly equivalent'] += 1
        assert s.srepr(e) == original
    for p, ss in sessions:
        counts.update({(p,k):v for k,v in ss.stats.items()})


def verify(seed,n):
    rng = Random(seed)
    xs = s.symbols('x:10')
    vs = [0, 1, -1, 2, -2, s.Rational(1,3), s.Rational(-2,3)]
    st=Counter()
    for j in range(n):
        if j % 5 == 0:
            e = X.random_poly(rng,xs,rng.randint(2,12))
        elif j % 5 == 1:
            a,z=xs[:2]
            e=z*s.Add(*(rng.choice(vs)*x+rng.choice(vs)*a*x for x in xs[2:]))
        elif j % 5 == 2:
            req,res=xs[:4],xs[4:]
            e=s.Add(*(X.random_poly(rng,req,4)*X.random_poly(rng,res,1)
                      for _ in range(4)))
        elif j % 5 == 3:
            a,b,c,u,v,w,x,y,z,t=xs
            e=(a+1)*(b+c*(a+1))*(1+u*v)+w*(a+b)+z*(x+y)
        else:
            poly=X.random_poly(rng,xs[:5],4)+1
            e=X.random_poly(rng,xs[5:],3)*poly+xs[0]*poly
        ds=[]
        for k in range(3):
            keys=[xs[0]] if j%5==1 and k==0 else rng.sample(xs,rng.randint(1,len(xs)))
            ds.extend({x:rng.choice(vs) for x in keys} for _ in range(2))
        ds.append(ds[0])
        check(e,ds,st)
    print('verify',seed,n,dict(st),flush=True)


def audit():
    a,b,c,x,y,z,u,v=s.symbols('a b c x y z u v')
    st=Counter()
    for e in (z*(x+a*x+y), z*(x-a*x+y), z*(x-a*x+b*y), z*(1+a*x),
              u*(x+a*x+b*y+c), x*(y+a*y+b*z), (x+1)*(a*x+y), a*x+x+y,
              (a+1)*(b+c*(a+1))*(1+x*y), x*(a+b)+y*(a+b),
              (a*x+b)*(c+y)+z, x/y, s.Add(x,x,evaluate=False),
              s.Integral(x+y,(x,0,1)), s.sqrt(x)+y):
        check(e,[{a:-1},{a:1,b:0},{a:0,b:0,c:0},{b:0,c:-1},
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

    # Local view: unrelated global key changes must not alter hit positions.
    e=z*(x+a*x+b*y)+u*(y+c*y)
    ss=Session(e,'meet')
    for i in range(5):
        d={a:-1,s.Symbol('absent'+str(i)):1}
        assert _aresame(ss.run(d),e.subs(d))
    assert ss.stats['borrowed local views'] >= 4
    # Direct projection/collision paths and subsequent adaptive promotion.
    e=z*(x+a*x+y+b*y)
    ss=Session(e,'defer')
    for d in ({a:1},{b:-1},{a:2,b:1},{a:-1},{b:2}):
        assert _aresame(ss.run(d),e.subs(d))
    assert ss.stats['projection promotions']>0
    assert ss.stats['projection scan visits']>0
    print('audit',dict(st),'promotion',dict(ss.stats),flush=True)


def workload(label):
    if label.startswith(('tiny/','tiny-stable/','tiny-sparse/')):
        kind,n,w,c=label.split('/')
        n,w,c=int(n),int(w),int(c)
        xs=s.symbols('x:'+str(n*w))
        aa=s.symbols('a:'+str(n*w))
        uu=s.symbols('u:'+str(n))
        rng=Random(3343)
        e=s.Add(*(uu[i]*s.Add(*(xs[i*w+j]+aa[i*w+j]*xs[i*w+j]
                                for j in range(w)),s.Integer(1))
                  for i in range(n)))
        ds=[]
        for k in range(c):
            chosen=(range(n) if kind!='tiny-sparse' else rng.sample(range(n),max(1,n//10)))
            d={}
            for i in chosen:
                j=0 if kind=='tiny-stable' else rng.randrange(w)
                d[aa[i*w+j]]=s.Integer(rng.choice((-1,0,2)))
            if kind=='tiny-stable':
                d[s.Symbol('missing'+str(k))]=s.S.One
            ds.append(d)
        return e,ds
    return C.workload(label)


def bench(reps,labels,modes,warm):
    for label in labels:
        e,ds=workload(label)
        want=[e.subs(d) for d in ds]
        ref=C.Session(e,'handoff')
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
                    if mode in POLICIES or mode=='c':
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
    p.add_argument('--seed',type=int,default=3341)
    p.add_argument('--n',type=int,default=400)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('c',)+POLICIES)
    p.add_argument('--select',nargs='+',default=['reported/partial/12','partial/factored',
        'tiny/60/2/12','tiny/60/6/12','tiny-stable/60/2/12',
        'tiny-sparse/60/6/12','tiny/60/6/1','nested/500/12',
        'nested-shared/500/12','nested-dense/100/12','nested-collapse/100/12'])
    args=p.parse_args()
    print(sys.version,s.__version__,s.__file__,flush=True)
    if args.command=='audit':audit()
    elif args.command=='verify':verify(args.seed,args.n)
    elif args.command=='memory':memory(args.select,args.modes,args.reps)
    else:bench(args.reps,args.select,tuple(args.modes),args.warm)
