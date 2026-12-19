"""F33b: merge against retained terms using existing symbol postings.

Experimental, strict F32z admission only. AI-assisted GPT-6.2.
Reconstructs the F33-style sparse publication control from F32z, then compares
an eager coefficient-key index with lookup in the existing symbol postings
and a view-local memo of those lookups. Never modifies the SymPy classes.
"""
from collections import Counter, defaultdict
from functools import cmp_to_key
from random import Random
from statistics import median
from time import perf_counter_ns
import argparse
import gc
import tracemalloc
import sys

import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from sympy.core.parameters import distribute

import f32x as X
import f32y as Y
import f32z as Z

CMP = cmp_to_key(Basic.compare)


def flat_key(t):
    return tuple(a for _, _, a in t.factors)


def make_key_index(body, stats):
    index = {}
    for i, t in enumerate(body.terms):
        if not t.sums:
            index[flat_key(t)] = i
    stats['key index entries'] += len(index)
    return index


def lookup_postings(body, postings, key, stats):
    """Any retained equal key must contain each of its residual bases."""
    smallest = None
    for a in key:
        base = a.base if type(a) is s.Pow else a
        positions = postings.get(base, ())
        if smallest is None or len(positions) < len(smallest):
            smallest = positions
        if not smallest:
            return None
    assert smallest is not None
    for i in smallest:
        stats['candidate visits'] += 1
        t = body.terms[i]
        if t.sums or len(t.factors) != len(key):
            continue
        if all(a == entry[2] for a, entry in zip(key, t.factors)):
            return i
    return None


def emit_term(key, value):
    c = s.Rational(value)
    if not key:
        return c
    if c is s.S.One:
        return key[0] if len(key) == 1 else s.Mul._from_args(
            key, is_commutative=True)
    if len(key) > 1:
        return s.Mul._from_args((c,) + key, is_commutative=True)
    return s.Mul(c, key[0])


def merge(session, plan, vals):
    body = session.body
    st = session.stats
    if not plan.affected:
        st['miss'] += 1
        return body.source
    if type(body.source) is not s.Add:
        st['non-Add publications'] += 1
        return Z.publish_full(body, plan, vals, st)

    roots = body.source.args
    constant = X.number(roots[0]) if type(roots[0]) in Z.R else 0
    first = int(bool(constant))

    # All incoming nonconstant keys are canonical subtuples of the original
    # monomial's factors. Any nested coefficient sum is wholly evaluated.
    d = {}
    for i in plan.affected:
        v, key = Z.full_term(body.terms[i], vals, st)
        Z.add_contribution(d, v, key, st)
    constant += d.pop((), 0)
    removed = set(plan.affected)
    retained = len(roots) - first - len(removed)
    changed = []
    for key, v in d.items():
        if retained:
            i = session.lookup(key)
            if i is not None and i not in plan.affected:
                removed.add(i)
                v += body.terms[i].coefficient
                st['retained collisions'] += 1
                if not v:
                    st['retained cancellations'] += 1
                    continue
        changed.append(emit_term(key, v))

    # A dense result needs sorting, not many binary searches. This shared
    # threshold is an experimental policy, not a tuned production constant.
    if not retained or len(changed) * 8 > len(roots):
        out = [a for i, a in enumerate(roots) if i >= first and i not in removed]
        out.extend(changed)
        out.sort(key=CMP)
        st['dense publications'] += 1
        st['dense sort entries'] += len(out)
    else:
        # Sort only incoming terms, locate insertion points in the old
        # canonical ordering, then borrow unchanged slices. Deleted terms
        # may still serve as binary-search landmarks.
        changed.sort(key=CMP)
        inserts = defaultdict(list)
        for a in changed:
            lo, hi = first, len(roots)
            while lo < hi:
                mid = (lo + hi) // 2
                st['binary comparisons'] += 1
                if Basic.compare(roots[mid], a) < 0:
                    lo = mid + 1
                else:
                    hi = mid
            inserts[lo].append(a)
        out = []
        pos = first
        for i in sorted(removed | inserts.keys()):
            if i > pos:
                out.extend(roots[pos:i])
                st['borrowed slices'] += 1
                st['borrowed terms'] += i - pos
            out.extend(inserts.get(i, ()))
            pos = i + int(i in removed)
        if pos < len(roots):
            out.extend(roots[pos:])
            st['borrowed slices'] += 1
            st['borrowed terms'] += len(roots) - pos
        st['sparse publications'] += 1

    if constant:
        out.insert(0, s.Rational(constant))
    st['merge publications'] += 1
    return s.Add._from_args(tuple(out), is_commutative=True)


class Session:
    """Same strict body/view as Z; additional indexes private to the caller."""
    def __init__(self, source, mode, stats=None):
        assert mode in ('keys', 'postings', 'memo', 'auto')
        self.source = source
        self.mode = mode
        self.stats = stats if stats is not None else Counter()
        self.attempted = False
        self.body = self.index = self.plan = self.key_index = None
        self.memo = {}
        self.probes = 0

    def ensure_postings(self):
        if self.index is None:
            self.index = Y.build_index(self.body, self.stats)

    def lookup(self, key):
        st = self.stats
        st['lookups'] += 1
        if self.mode == 'keys' or (self.mode == 'auto' and
                self.probes >= len(self.body.terms)):
            if self.key_index is None:
                self.key_index = make_key_index(self.body, st)
            return self.key_index.get(key)
        if self.mode in ('memo', 'auto') and key in self.memo:
            st['memo hits'] += 1
            return self.memo[key]
        self.ensure_postings()
        before = st['candidate visits']
        i = lookup_postings(self.body, self.index, key, st)
        self.probes += st['candidate visits'] - before
        if self.mode in ('memo', 'auto'):
            self.memo[key] = i
            st['memo entries'] += 1
        return i

    def run(self, mapping, **kwargs):
        st = self.stats
        vals = X.rules(mapping)
        if kwargs or not X.safe() or not vals:
            st['fallback'] += 1
            return self.source.subs(mapping, **kwargs)
        if not self.attempted:
            self.body = Y.acquire(self.source, st)
            self.attempted = True
        if self.body is None or not self.body.required.issubset(vals.keys()):
            st['fallback'] += 1
            return self.source.subs(mapping)
        if self.plan is None or self.plan.keys != vals.keys():
            if self.plan is not None:
                self.ensure_postings()
            self.plan = Z.view(self.body, vals.keys(), self.index, st, False)
            self.memo.clear()
        else:
            st['borrowed views'] += 1
        st['admitted'] += 1
        return merge(self, self.plan, vals)


MODES = ('keys', 'postings', 'memo', 'auto')


def check(e, ds, stats, compare_reverse=True):
    sessions = [Session(e, mode) for mode in MODES]
    original = s.srepr(e)
    control = Z.Session(e)
    for d in ds:
        clear_cache()
        want = e.subs(d)
        ref = control.run(d)
        assert _aresame(ref, want), (e, d, ref, want)
        reverse = e.subs(list(reversed(tuple(d.items())))) if compare_reverse else None
        for ss in sessions:
            admitted = ss.stats['admitted']
            got = ss.run(d)
            assert _aresame(got, want), (ss.mode, e, d, got, want)
            if ss.stats['admitted'] != admitted:
                stats['admitted'] += 1
                if compare_reverse:
                    assert _aresame(got, reverse), (ss.mode, e, d, got, reverse)
            stats['comparisons'] += 1
        assert s.srepr(e) == original
    for ss in sessions:
        stats.update({(ss.mode, k): v for k, v in ss.stats.items()})


def verify(seed, n):
    rng = Random(seed)
    xs = s.symbols('x:8')
    vs = [0, 1, -1, 2, -2, s.Rational(1, 3), s.Rational(-2, 3)]
    st = Counter()
    for j in range(n):
        if j % 4 == 0:
            e = X.random_poly(rng, xs, rng.randint(2, 20))
        elif j % 4 == 1:
            # Force many retained collisions, including cancellation and
            # coefficient-dependent reordering.
            a = xs[0]
            e = s.Add(*(rng.choice(vs)*x**p + rng.choice(vs)*a*x**p
                       for x in xs[1:] for p in (1, 2, 3)), rng.choice(vs))
        elif j % 4 == 2:
            req = xs[:3]
            res = xs[3:]
            e = s.Add(*(X.random_poly(rng, req, 3)*X.random_poly(rng, res, 1)
                        for _ in range(4)))
        else:
            e = (X.random_poly(rng, xs, 3)+1)*X.random_poly(rng, xs, 4)
        ds = []
        for k in range(3):
            keys = ([xs[0]] if j % 4 == 1 and k == 0
                    else rng.sample(xs, rng.randint(1, len(xs))))
            ds.extend({x: rng.choice(vs) for x in keys} for _ in range(2))
        ds.append(ds[0])
        check(e, ds, st)
    print('verify', seed, n, dict(st), flush=True)


def audit():
    a, b, x, y, z = s.symbols('a b x y z')
    st = Counter()
    for e in (x+a*x+y+1, x-a*x+y+1, x-a*x, x+a*x, 2*x+a*x+2,
              a*x+b*y+x+y+3, x*y+a*x*y+z, a+x+z, x+a*x+z**2,
              (a+b)*x+y, a*x+(a+b)*x, a*x+y*x+b*z,
              (a+b)*x+y+z, x*y*z, x/y, s.Add(x,x,evaluate=False),
              s.Mul(y,x,evaluate=False), s.sqrt(x)+y,
              s.Integral(x+y,(x,0,1)), s.Function('f')(x)+y):
        check(e,[{a:-1}, {a:1,b:-1}, {a:0,b:0,x:1,y:0,z:0},
                 {a:-1,b:2}, {a:1}, {x:0,y:0}],st)
    for mode in MODES:
        e = 2*x+a*x+y
        d = {a:1}
        ss = Session(e, mode)
        assert _aresame(ss.run(d),e.subs(d))
        for context in (s.evaluate(False), distribute(False)):
            with context:
                assert _aresame(ss.run(d),e.subs(d))
        for mapping, kw in (({a:s.oo},{}), ({a:x},{}), ({a:1},{'simultaneous':True}),
                             ([(a,1)],{}), ({},{})):
            assert _aresame(ss.run(mapping,**kw),e.subs(mapping,**kw))
        registry = Basic._constructor_postprocessor_mapping
        registry[s.Symbol] = {'Add':[lambda a:a]}
        try:
            assert _aresame(ss.run(d),e.subs(d))
        finally:
            del registry[s.Symbol]
            clear_cache()
        assert ss.stats['fallback'] == 8
    e, ds = workload('fanout-dense/40/3')
    ss = Session(e, 'auto')
    for d in ds:
        assert _aresame(ss.run(d), e.subs(d))
    assert ss.key_index is not None
    assert ss.probes <= 2*len(ss.body.terms)
    print('audit', dict(st), 'auto promotion', dict(ss.stats), flush=True)


def workload(label):
    if label.startswith(('collide/', 'fanout/', 'fanout-late/', 'fanout-dense/', 'dense/')):
        kind, size, count = label.split('/')
        n, count = int(size), int(count)
        rng = Random(1238)
        xs = s.symbols('x:'+str(n))
        a = s.symbols('a:'+str(n))
        if kind == 'collide':
            # One targeted variable touches just two roots; each projection
            # introduces a contribution into an existing term.
            e = s.Add(*(x + a[i]*x for i,x in enumerate(xs)), 5)
            ds = [{a[i % n]:s.Integer(-1 if i % 2 else 2)} for i in range(count)]
        elif kind.startswith('fanout'):
            # Every residual key shares x; each posting list is now broad.
            x = xs[0]
            e = s.Add(*(x**(i+1) + a[i]*x**(i+1) for i in range(n)), 5)
            if kind == 'fanout-dense':
                ds = [{ai:s.Integer(rng.randint(-2,2)) for ai in a}
                      for _ in range(count)]
            else:
                ds = [{a[n-1-i % n if kind == 'fanout-late' else i % n]:
                       s.Integer(-1 if i % 2 else 2)} for i in range(count)]
        else:
            e = s.Add(*(x + a[i]*x for i,x in enumerate(xs)), 5)
            ds = [{ai:s.Integer(rng.randint(-2,2)) for ai in a} for _ in range(count)]
        return e, ds
    if label.startswith('collide-same/'):
        e, ds = workload(label.replace('collide-same','collide'))
        key = next(iter(ds[0]))
        return e,[{key:next(iter(d.values()))} for d in ds]
    return Z.workload(label)


def make_session(e, mode):
    if mode == 'z':
        return Z.Session(e)
    return Session(e,mode)


def bench(reps, labels, modes, warm):
    for label in labels:
        e, ds = workload(label)
        wants = [e.subs(d) for d in ds]
        times = defaultdict(list)
        results = {}
        for j in range(reps):
            for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
                clear_cache()
                ss = make_session(e, mode) if mode not in ('ordinary','xreplace') else None
                if warm and ss is not None:
                    ss.run(ds[0])
                    # retain body/index, but not warm constructor or subs caches
                    ss.stats.clear()
                clear_cache()
                start = perf_counter_ns()
                if mode == 'ordinary':
                    got = [e.subs(d) for d in ds]
                elif mode == 'xreplace':
                    got = [e.xreplace(d) for d in ds]
                else:
                    got = [ss.run(d) for d in ds]
                times[mode].append((perf_counter_ns()-start)/1e6)
                assert all(_aresame(a,b) for a,b in zip(got,wants)), (label, mode, got, wants)
                results[mode] = dict(ss.stats) if ss else {}
        print(label, 'retained' if warm else 'cold',
              {m:round(median(ts),4) for m,ts in times.items()},results,flush=True)


def memory(labels):
    for label in labels:
        e,ds=workload(label)
        for mode in ('z',)+MODES:
            clear_cache()
            gc.collect()
            tracemalloc.start()
            ss=make_session(e,mode)
            ss.run(ds[0])
            clear_cache()
            gc.collect()
            after_one,peak_one=tracemalloc.get_traced_memory()
            for d in ds[1:]:
                ss.run(d)
            clear_cache()
            gc.collect()
            after_all,peak_all=tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(label,mode,'KiB one/all/peak one/peak all',
                  [round(v/1024,2) for v in (after_one,after_all,peak_one,peak_all)],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('verify','audit','bench','memory'))
    p.add_argument('--seed',type=int,default=3321)
    p.add_argument('--n',type=int,default=500)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--warm',action='store_true')
    p.add_argument('--modes',nargs='+',default=('ordinary','xreplace','z')+MODES)
    p.add_argument('--select',nargs='+',default=['collide/500/12','collide-same/500/12',
        'fanout/500/12','dense/150/12','flat-changing/1000/12','reported/84/all'])
    args=p.parse_args()
    print(sys.version,s.__version__,s.__file__,flush=True)
    if args.command=='verify':
        verify(args.seed,args.n)
    elif args.command=='audit':
        audit()
    elif args.command=='bench':
        bench(args.reps,args.select,tuple(args.modes),args.warm)
    else:
        memory(args.select)
