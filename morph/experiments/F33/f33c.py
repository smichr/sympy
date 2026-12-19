"""F33c: local projections and sparse Add merge inside partial coefficient sums.

AI-assisted GPT-6.2. Standalone experiment against the combined asubs+psubs
archive, not a change to SymPy or its public substitution semantics.
"""
from collections import Counter, defaultdict
from random import Random
from statistics import median
from time import perf_counter_ns
import argparse
import sys

import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from sympy.core.parameters import distribute

import f32x as X
import f32y as Y
import f32z as Z
import f33b as B

O = s.S.One
MISS = object()


class Node:
    """One retained sum body, one projected view, optional demand index."""
    def __init__(self, body, stats):
        self.body = body
        self.stats = stats
        self.mode = 'auto'
        self.index = self.key_index = None
        self.memo = {}
        self.probes = 0
        self.keys = None
        self.affected = None

    ensure_postings = B.Session.ensure_postings
    lookup = B.Session.lookup

    def project(self, keys):
        if keys != self.keys:
            self.ensure_postings()
            hits = set()
            for key in keys:
                positions = self.index.get(key, ())
                self.stats['postings read'] += len(positions)
                hits.update(positions)
            self.keys = keys
            self.affected = frozenset(hits)
            self.memo.clear()
            self.stats['node views'] += 1
        else:
            self.stats['borrowed node views'] += 1
        return self.affected


def flat_status(key):
    """0 = unsupported factor; 1 = flat but needs normalization; 2 = canonical."""
    bases = set()
    repeated = False
    for a in key:
        if X.plain(a):
            b = a
        elif type(a) is s.Pow and X.plain(a.base) and type(a.exp) in X.R and a.exp.is_Integer and a.exp > 1:
            b = a.base
        else:
            return 0
        repeated |= b in bases
        bases.add(b)
    return 1 if repeated or not X.ordered(key) else 2


def normalized(d, st):
    """Return only certified flat contributions; no assumptions on other keys."""
    out = {}
    for k, v in d.items():
        status = flat_status(k)
        if status == 2:
            Z.add_contribution(out, v, k, st)
            continue
        if not status:
            st['nonflat rejected before normalization'] += 1
            return None
        # A native child handoff can introduce factors not yet ordered or
        # repeated bases. Let ordinary Mul normalize this changed term only.
        a = s.Mul(s.Rational(v), *k)
        st['changed normalization'] += 1
        if type(a) in X.R:
            Z.add_contribution(out, X.number(a), (), st)
            continue
        if type(a) is s.Mul:
            args = a.args
            c = X.number(args[0]) if type(args[0]) in X.R else 1
            k = args[1:] if type(args[0]) in X.R else args
        else:
            c, k = 1, (a,)
        if flat_status(k) != 2:
            return None
        Z.add_contribution(out, c, k, st)
    return out


def conventional(source, changed, d, st):
    roots = source.args if type(source) is s.Add else (source,)
    out = [a for i, a in enumerate(roots) if i not in changed]
    st['ordinary retained terms'] += len(out)
    Z.emit(d, out, st)
    st['ordinary sum publications'] += 1
    return s.Add(*out)


def merge_delta(node, changed, d, handoff):
    """Mathematical merge on certified normalized contributions only."""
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

    new = [B.emit_term(k, v) for k, v in incoming.items()]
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


MODES = ('project', 'merge', 'handoff')


class Session:
    def __init__(self, source, mode, stats=None):
        assert mode in MODES
        self.source = source
        self.mode = mode
        self.stats = stats if stats is not None else Counter()
        self.body = self.root = None
        self.attempted = False
        self.nodes = {}

    def node(self, terms, source):
        ident = id(terms)
        if ident not in self.nodes:
            self.nodes[ident] = Node(Y.Body(source, terms, frozenset()), self.stats)
            self.stats['nested nodes'] += 1
        return self.nodes[ident]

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
                self.root = Node(self.body, st)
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


def classify(got, want, counts, key, allow):
    if _aresame(got, want):
        counts[key, 'structural'] += 1
    else:
        assert allow and Z.poly_equal(got, want), (key, got, want)
        counts[key, 'exactly equivalent'] += 1


def check(e, ds, totals, examples):
    sessions = [Session(e, mode) for mode in MODES]
    ref = Z.Session(e, True)
    original = s.srepr(e)
    for d in ds:
        clear_cache()
        want = e.subs(d)
        z = ref.run(d)
        for ss in sessions:
            before = ss.stats['partial']
            got = ss.run(d)
            partial = ss.stats['partial'] != before
            # Projection and merge without handoff are intended to reproduce
            # the same structure as F32z-relaxed. Native handoff may alter
            # representation, but only inside the exact polynomial grammar.
            assert ss.mode == 'handoff' or _aresame(got, z), (ss.mode, e, d, got, z)
            classify(got, z, totals, (ss.mode, 'Z'), partial and ss.mode=='handoff')
            classify(got, want, totals, (ss.mode, 'subs'), partial)
            if partial and not _aresame(got, want) and len(examples) < 8:
                examples.append((ss.mode, str(e), str(d), str(got), str(want)))
        assert s.srepr(e) == original
    for ss in sessions:
        totals.update({(ss.mode,k):v for k,v in ss.stats.items()})


def verify(seed, n):
    rng = Random(seed)
    xs = s.symbols('x:10')
    vs = [0, 1, -1, 2, -2, s.Rational(1,3), s.Rational(-2,3)]
    totals, examples = Counter(), []
    for j in range(n):
        if j % 5 == 0:
            e = X.random_poly(rng, xs, rng.randint(2,12))
        elif j % 5 == 1:
            a,z = xs[:2]
            e = z*s.Add(*(rng.choice(vs)*x + rng.choice(vs)*a*x for x in xs[2:]))
        elif j % 5 == 2:
            req, res = xs[:4], xs[4:]
            e = s.Add(*(X.random_poly(rng, req, 4)*X.random_poly(rng, res, 1)
                        for _ in range(4)))
        elif j % 5 == 3:
            a,b,c,u,v,w,x,y,z,t = xs
            e = (a+1)*(b+c*(a+1))*(1+u*v)+w*(a+b)+z*(x+y)
        else:
            poly = X.random_poly(rng, xs[:5],4)+1
            e = X.random_poly(rng, xs[5:],3)*poly + xs[0]*poly
        ds = []
        for k in range(3):
            keys = [xs[0]] if j%5==1 and k==0 else rng.sample(xs,rng.randint(1,len(xs)))
            ds.extend({x:rng.choice(vs) for x in keys} for _ in range(2))
        ds.append(ds[0])
        check(e,ds,totals,examples)
    print('verify',seed,n,dict(totals),'examples',examples,flush=True)


def audit():
    a,b,c,x,y,z,u,v = s.symbols('a b c x y z u v')
    examples, st = [], Counter()
    for e in (z*(x+a*x+y), z*(x-a*x+y), z*(x-a*x+b*y), z*(1+a*x),
              u*(x+a*x+b*y+c), x*(y+a*y+b*z), (x+1)*(a*x+y), a*x+x+y,
              (a+1)*(b+c*(a+1))*(1+x*y), x*(a+b)+y*(a+b),
              (a*x+b)*(c+y)+z, x/y, s.Add(x,x,evaluate=False),
              s.Integral(x+y,(x,0,1)), s.sqrt(x)+y):
        check(e, [{a:-1},{a:1,b:0},{a:0,b:0,c:0},{b:0,c:-1},
                  {x:0,y:0,a:1,b:1,c:2,z:0}, {a:-1,b:0,c:0}],
              st,examples)
    for mode in MODES:
        e = z*(x+a*x+b*y)
        ss = Session(e, mode)
        d = {a:-1}
        assert Z.poly_equal(ss.run(d), e.subs(d))
        for ctx in (s.evaluate(False), distribute(False)):
            with ctx:
                assert _aresame(ss.run(d), e.subs(d))
        for mapping, kw in (({a:s.oo},{}),({a:x},{}),({a:1},{'simultaneous':True}),
                            ([(a,1)],{}),({},{})):
            assert _aresame(ss.run(mapping,**kw),e.subs(mapping,**kw))
        registry = Basic._constructor_postprocessor_mapping
        registry[s.Symbol] = {'Add':[lambda a:a]}
        try:
            assert _aresame(ss.run(d),e.subs(d))
        finally:
            del registry[s.Symbol]
            clear_cache()
        assert ss.stats['fallback']==8
    print('audit',dict(st),'examples',examples,flush=True)


def workload(label):
    if label.startswith(('nested/','nested-same/','nested-dense/','nested-shared/','nested-collapse/')):
        kind,size,count=label.split('/')
        n,c=int(size),int(count)
        xs=s.symbols('x:'+str(n))
        aa=s.symbols('a:'+str(n))
        u,v,w=s.symbols('u v w')
        e0=s.Add(*(x+a*x for x,a in zip(xs,aa)),s.Integer(2))
        if kind=='nested-shared':
            e=u*e0+v*e0+w*e0
        else:
            e=u*e0+v
        rng=Random(3313)
        if kind=='nested-dense':
            ds=[{a:s.Integer(rng.randint(-2,2)) for a in aa} for _ in range(c)]
        elif kind=='nested-collapse':
            ds=[{a:s.Integer(-1) for a in aa} for _ in range(c)]
        elif kind=='nested-same':
            ds=[{aa[0]:s.Integer(-1 if i%2 else 2)} for i in range(c)]
        else:
            ds=[{aa[i%n]:s.Integer(-1 if i%2 else 2)} for i in range(c)]
        return e,ds
    return Z.workload(label)


def bench(reps, labels, modes, warm):
    for label in labels:
        e, ds = workload(label)
        want = [e.subs(d) for d in ds]
        times, counts, differences = defaultdict(list), {}, Counter()
        for j in range(reps):
            for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
                clear_cache()
                ss = (Z.Session(e,True) if mode=='z-poly' else Session(e,mode)
                      if mode in MODES else None)
                if warm and ss is not None:
                    ss.run(ds[0]); ss.stats.clear()
                clear_cache()
                t = perf_counter_ns()
                if mode=='ordinary':
                    got=[e.subs(d) for d in ds]
                elif mode=='xreplace':
                    got=[e.xreplace(d) for d in ds]
                else:
                    got=[ss.run(d) for d in ds]
                times[mode].append((perf_counter_ns()-t)/1e6)
                for a,b in zip(got,want):
                    if not _aresame(a,b):
                        assert Z.poly_equal(a,b),(label,mode,a,b)
                        differences[mode]+=1
                counts[mode]=dict(ss.stats) if ss is not None else {}
        print(label,'retained' if warm else 'cold',
              {k:round(median(v),4) for k,v in times.items()},
              'differences',dict(differences),'counts',counts,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('verify','audit','bench'))
    p.add_argument('--seed',type=int,default=3331)
    p.add_argument('--n',type=int,default=300)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--modes',nargs='+',default=('ordinary','xreplace','z-poly')+MODES)
    p.add_argument('--select',nargs='+',default=['nested/500/12','nested-same/500/12',
      'nested-shared/500/12','nested-dense/100/12','nested-collapse/100/12',
      'reported/partial/12','partial/factored'])
    p.add_argument('--warm',action='store_true')
    args=p.parse_args()
    print(sys.version,s.__version__,s.__file__,flush=True)
    if args.command=='audit':
        audit()
    elif args.command=='verify':
        verify(args.seed,args.n)
    else:
        bench(args.reps,args.select,tuple(args.modes),args.warm)
