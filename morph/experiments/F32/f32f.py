"""F32f: parent admission and conservative unknown support experiment."""
from collections import Counter
from contextlib import contextmanager
from itertools import product
from types import FunctionType
import sympy as s
from sympy.core.basic import Basic, _aresame
from sympy.core.kind import NumberKind, UndefinedKind
from sympy.core.parameters import global_parameters as gp
from sympy.calculus.accumulationbounds import AccumBounds
from sympy.matrices.expressions import MatrixExpr
from sympy.tensor.tensor import TensExpr
import f32e as e

class UnknownSupport:
    def __contains__(self, key):
        return True
    def __iter__(self):
        return iter(())

UNKNOWN = UnknownSupport()


def support(a, memo):
    known = ORIGINAL_SUPPORT(a, memo)
    return UNKNOWN if known is None else known


def admissible(a):
    return (isinstance(a, s.Expr) and a.kind in (NumberKind, UndefinedKind)
            and a.is_commutative is True and not a.is_Order
            and not isinstance(a, (AccumBounds, MatrixExpr, TensExpr))
            and a is not s.zoo and not a.is_Number)


def pieces(a, memo):
    c, items = s.S.Zero, {}
    for t in a.args if type(a) is s.Add else (a,):
        if type(t) in e.f32a.R:
            c += t
            continue
        if not admissible(t):
            return None
        k,b = t.as_coeff_Mul() if t.is_Mul else (s.S.One,t)
        if (type(k) not in e.f32a.R or not k or not admissible(b)
                or b.is_Add or b in items or not _aresame(k*b,t)):
            return None
        if b.is_Pow and b.base.is_Number and (b.exp.is_Integer or
                (b.exp.is_Rational and b.exp.is_negative)):
            return None
        items[b] = k,t,support(t,memo)
    return c,items


ORIGINAL_SUPPORT = FunctionType(e.support.__code__, e.support.__globals__.copy())
ORIGINAL_SUPPORT.__globals__["support"] = ORIGINAL_SUPPORT
ORIGINAL_EVENT = e.Working.event


def event(self, old, new, st):
    # Unknown keys are always candidates. Scan mode avoids maintaining a second index.
    if not e.f32a.plain(old) or ORIGINAL_SUPPORT(new,{}) is None:
        return False
    return ORIGINAL_EVENT(self,old,new,st)


@contextmanager
def installed(stats=None):
    old = e.pieces,e.support,e.safe,e.Working.event
    e.pieces,e.support,e.safe,e.Working.event = pieces,support,lambda: gp.evaluate and gp.distribute and not Basic._constructor_postprocessor_mapping,event
    # The registry normally contains matrix callbacks; reject custom callbacks,
    # but allow the standard matrix registrations only for scalar terms.
    e.safe = lambda: gp.evaluate and gp.distribute and all(issubclass(k,(MatrixExpr,TensExpr)) for k in Basic._constructor_postprocessor_mapping)
    try:
        with e.installed(False,stats):
            yield
    finally:
        e.pieces,e.support,e.safe,e.Working.event = old


def verify():
    x,y,z=s.symbols('x y z')
    terms=[s.tan(x),s.gamma(x),s.erf(x),s.Abs(x),s.floor(x),s.Integral(x,(x,0,y)),s.Sum(x,(x,1,y)),s.Derivative(s.Function('f')(x),x),s.Piecewise((x,x>0),(y,True)),s.conjugate(x),s.re(x),s.Max(x,y),s.Mod(x,y),s.factorial(x)]
    st=Counter(); n=0
    for a,b in product(terms,repeat=2):
        expr=2*a+3*b+z
        for rules in ([(x,y),(y,2)],[(y,x),(x,3)],[(x,z+1),(z,2)]):
            want=expr.subs(rules)
            with installed(st):
                got=expr.subs(rules)
            assert _aresame(got,want),(expr,rules,got,want)
            n+=1
    print(n,st)

if __name__=='__main__':
    verify()
