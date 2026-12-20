"""F34 benchmarks: cold and retained, with optional F33m comparison.

AI-assisted (GPT-6.2). The core module has no dependency on the archive.
Specify --archive DIR only to compare against the published F33m head2.
"""
import argparse
import gc
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
import tracemalloc

import sympy as s
from sympy.core.basic import _aresame
from sympy.core.cache import clear_cache

from morph import Session
from workloads import reported_poly


def workloads(label):
    if label.startswith('reported'):
        e,ds=reported_poly(label=='reported-full')
        if label=='reported-single':
            ds=ds[:1]
        return e,ds
    a,b,c,x,y,z=s.symbols('a b c x y z')
    if label=='flat-sparse':
        us=s.symbols('u:200')
        return s.Add(*us)+a*x+y+z, [{a:i} for i in range(-6,6)]
    if label=='anchored':
        us=s.symbols('u:60')
        return s.Add(*(u*(i+a*x+y) for i,u in enumerate(us,1))), [{a:i} for i in range(-6,6)]
    if label=='fallback':
        e=s.Add(*((z**i)*(a+1)*(b+c*(a+1))*(1+x*y) for i in range(1,21)))
        return e,[{b:s.Integer(i%3),c:s.Integer(-1),x:s.Rational(i,3)} for i in range(1,13)]
    raise ValueError(label)


def run(args):
    modes = ['ordinary','F34']
    if args.archive:
        sys.path.insert(0,str(Path(args.archive).resolve()))
        import f33m
        modes.append('F33m')
    def make(e, mode):
        if mode=='ordinary':
            return e.subs
        if mode=='F34':
            return Session(e).run
        return f33m.make_session(e,'head2').run
    print(sys.version,s.__version__,s.__file__,flush=True)
    for label in args.select:
        e,ds=workloads(label)
        reps=1 if label=='reported-full' else args.reps
        clear_cache()
        want=[e.subs(d) for d in ds]
        for warm in (False,True):
            times={m:[] for m in modes}
            differences={m:0 for m in modes}
            paths={}
            for j in range(reps):
                for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
                    clear_cache()
                    if warm:
                        f=make(e,mode)
                        f(ds[0])
                        clear_cache()
                    start=perf_counter_ns()
                    if not warm:
                        f=make(e,mode)
                    got=[f(d) for d in ds]
                    times[mode].append((perf_counter_ns()-start)/1e6)
                    differences[mode]+=sum(not _aresame(a,b) for a,b in zip(got,want))
                    if mode=='F34':
                        assert all(_aresame(a,b) for a,b in zip(got,want))
                        paths[mode]=f.__self__.last_path
            print(label,'retained' if warm else 'cold',reps,
                  {m:round(median(t),4) for m,t in times.items()},
                  'structural differences',differences,'last paths',paths,flush=True)
        # Measured separately from time; incremental retained/peak allocations.
        for mode in modes[1:]:
            clear_cache()
            gc.collect()
            tracemalloc.start()
            f=make(e,mode)
            got=[f(d) for d in ds]
            del got
            clear_cache()
            gc.collect()
            end,peak=tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(label,mode,'KiB retained/peak',[round(end/1024,2),round(peak/1024,2)],flush=True)
            del f


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive')
    p.add_argument('--select',nargs='+',default=['reported-single','reported-partial','reported-full','flat-sparse','anchored','fallback'])
    p.add_argument('--reps',type=int,default=3)
    run(p.parse_args())
