"""F35: test-only evaluation of the unchanged F34 Session.

AI-assisted (GPT-6.2). The optional monitored dispatcher is installed
only in this test process and restored in finally. No production patch.
Every successful native invocation is checked against original subs,
and the candidate result is returned to the unmodified test. Legacy
calls retain original semantics. This is not an overhead benchmark.
"""
import argparse
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path
import sys
from time import perf_counter_ns
from statistics import median

# Select SymPy's pytest-compatible test helpers before importing SymPy.
sys._running_pytest = True

import pytest
import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.cache import clear_cache
from morph import Session, plain, _NUM

CORE = ['core/tests']
CROSS = [
    'calculus/tests/test_util.py',
    'functions/elementary/tests/test_piecewise.py',
    'polys/tests/test_polytools.py',
    'solvers/tests/test_inequalities.py',
    'solvers/tests/test_numeric.py',
    'solvers/tests/test_polysys.py',
    'solvers/ode/tests/test_subscheck.py',
    'integrals/tests/test_rationaltools.py',
    'integrals/tests/test_lineintegrals.py',
    'matrices/tests/test_solvers.py',
]
ROOT = Path(s.__file__).resolve().parent
ORIGINAL = Basic.subs


def numeric(v):
    return type(v) is int or type(v) in _NUM


def classification(args, kwargs):
    if kwargs:
        return 'options'
    if len(args) == 2:
        a,b = args
        if plain(a):
            if numeric(b):
                return 'pair numeric'
            if plain(b):
                return 'pair symbol'
            return 'pair other rhs'
        return 'pair compound/other'
    if len(args) != 1:
        return 'other signature'
    d = args[0]
    if type(d) is not dict:
        return 'non-dict sequence/other'
    if not d:
        return 'empty dict'
    if all(plain(k) and numeric(v) for k,v in d.items()):
        return 'numeric dict'
    if all(plain(k) and plain(v) for k,v in d.items()):
        return 'symbol dict'
    if all(plain(k) for k in d):
        return 'plain-symbol other dict'
    return 'compound/other dict'


def caller():
    f = sys._getframe(2)
    file = f.f_code.co_filename.replace('\\','/')
    root = ROOT.as_posix() + '/'
    if file.startswith(root):
        path = file[len(root):]
        scope = 'test' if 'tests' in path.split('/') or path.startswith('conftest.py') else 'source'
        return scope, path + ':' + str(f.f_lineno)
    return 'external', 'external'


def print_census(counts, sites, paths, matches):
    for (scope, kind), n in sorted(counts.items()):
        print('CALL', scope, kind, n)
    for (scope, path), n in sorted(paths.items()):
        print('PATH',scope,path,n)
    for (scope, site, kind), n in sites.most_common(40):
        print('SITE',scope,site,kind,n)
    print('NATIVE_CHECKS',matches,flush=True)


def sample_timings(samples):
    # After restoring Basic.subs, time actual observed non-test callers.
    # Clear global caches outside the clock; independent cold Session for
    # each call. No claim these selected examples are an unbiased sample.
    for (site,path),(self,args,d) in sorted(samples.items()):
        # Cap expense on pathological source calls.
        med={}
        for mode in ('ordinary','cold','retained'):
            if mode=='retained':
                f=Session(self).run
                f(d)
            times=[]
            for _ in range(7):
                clear_cache()
                start=perf_counter_ns()
                if mode=='ordinary':
                    out=ORIGINAL(self,*args)
                elif mode=='cold':
                    out=Session(self).run(d)
                else:
                    out=f(d)
                times.append((perf_counter_ns()-start)/1000)
            med[mode]=round(median(times),3)
        print('REAL_SAMPLE', site, path, type(self).__name__,len(d),med,flush=True)


def run(group, compare, no_samples, pair_adapter, pytest_args):
    counts,sites,paths=Counter(),Counter(),Counter()
    path_kinds=Counter()
    matches=0
    samples={}
    active=False
    mismatch=0

    @wraps(ORIGINAL)
    def monitored(self,*args,**kwargs):
        nonlocal active,matches,mismatch
        if active:
            return ORIGINAL(self,*args,**kwargs)
        scope,site=caller()
        kind=classification(args,kwargs)
        counts[scope,kind]+=1
        sites[scope,site,kind]+=1
        if not compare or not (kind=='numeric dict' or (pair_adapter and kind=='pair numeric')):
            return ORIGINAL(self,*args,**kwargs)
        mapping=args[0] if kind=='numeric dict' else {args[0]:args[1]}
        active=True
        try:
            session=Session(self)
            got=session.run(mapping)
            path=session.last_path
            paths[scope,path]+=1
            path_kinds[scope,kind,path]+=1
            if path!='legacy':
                expected=ORIGINAL(self,*args,**kwargs)
                if not _aresame(got,expected):
                    mismatch+=1
                    print('MISMATCH',site,path,repr(self)[:2000],repr(mapping)[:800],
                          repr(got)[:2000],repr(expected)[:2000],flush=True)
                    raise AssertionError('F34 native structural mismatch')
                matches+=1
            if scope=='source' and not no_samples:
                key=(site,path)
                # One example per site/path; bounded by path category.
                if key not in samples and sum(k[1]==path for k in samples)<8:
                    samples[key]=(self,args,mapping.copy())
            return got
        finally:
            active=False

    print('ENV',sys.version,s.__version__,s.__file__,pytest.__version__,flush=True)
    print('GROUP',group, 'verified candidate' if compare else 'census only', 'pair adapter',pair_adapter,flush=True)
    Basic.subs=monitored
    try:
        files=CORE if group=='core' else CROSS
        code=pytest.main(['-q','--tb=short','--disable-warnings','-m','not slow and not tooslow',
                          *pytest_args,*[str(ROOT/f) for f in files]])
    finally:
        Basic.subs=ORIGINAL
        print_census(counts,sites,paths,matches)
        for (scope,kind,path),n in sorted(path_kinds.items()):
            print('PATH_KIND',scope,kind,path,n)
        print('MISMATCH_COUNT',mismatch,flush=True)
    if not no_samples:
        sample_timings(samples)
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['core','cross'])
    p.add_argument('--census-only',action='store_true')
    p.add_argument('--no-samples',action='store_true')
    p.add_argument('--pair-adapter',action='store_true',help='test-only adapter of one plain symbol/numeric pair to a one-entry dict')
    a,rest=p.parse_known_args()
    sys.exit(run(a.group,not a.census_only,a.no_samples,a.pair_adapter,rest))
