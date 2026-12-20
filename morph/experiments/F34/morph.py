"""MORPH F34: independent exact rational-polynomial substitution prototype.

AI-assisted (GPT-6.2), research only. No modifications to SymPy and no
new public API. A Session is a retained, single-threaded caller-owned
receiver for one immutable ordinary expression. Unsupported inputs use
ordinary subs, with the original arguments and options.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cmp_to_key

from sympy import Add, Mul, Pow, Rational, S, Symbol
from sympy.core.basic import Basic
from sympy.core.parameters import global_parameters

_NUM = {type(S(i)) for i in (-2, -1, 0, 1, 2)} | {type(S.Half), type(Rational(2, 3))}
_TYPES = (Add, Mul, Pow, Symbol, *_NUM)
_MISSING = object()
_ORDER = cmp_to_key(Basic.compare)


def plain(a):
    return type(a) is Symbol and not a._assumptions_orig


def number(a):
    return int(a.p) if a.q == 1 else Fraction(int(a.p), int(a.q))


def _rules(mapping, kwargs):
    """Recognize only independent exact numeric replacements."""
    if (kwargs or type(mapping) is not dict
            or not global_parameters.evaluate or not global_parameters.distribute):
        return None
    if any({'Add', 'Mul', 'Pow'}.intersection(methods)
           and any(issubclass(t, cls) for t in _TYPES)
           for cls, methods in Basic._constructor_postprocessor_mapping.items()):
        return None
    values = {}
    for k, v in mapping.items():
        if not plain(k):
            return None
        if type(v) is int:
            values[k] = v
        elif type(v) in _NUM:
            values[k] = number(v)
        else:
            return None
    return values


def _ordered(args):
    return all(Basic.compare(a, b) < 0 for a, b in zip(args, args[1:]))


@dataclass(frozen=True, slots=True, eq=False)
class Factor:
    base: Symbol
    power: int
    source: Basic


@dataclass(frozen=True, slots=True, eq=False)
class Term:
    source: Basic
    coefficient: int | Fraction
    factors: tuple
    children: tuple
    key: tuple
    support: frozenset


@dataclass(frozen=True, slots=True, eq=False)
class Body:
    source: Basic
    terms: tuple
    support: frozenset
    child_support: frozenset


class _Decline(Exception):
    pass


def acquire(source):
    """Validate canonical exact positive-power polynomials without rebuilding.

    An Add is a sequence of distinct coefficient/factor keys; a Mul is
    rational coefficient times distinct positive symbol powers and distinct
    Add children. Shared child bodies are acquired once by source identity.
    Reject held/noncanonical expressions rather than guessing their meaning.
    """
    memo = {}

    def term(expr):
        if type(expr) in _NUM:
            return Term(expr, number(expr), (), (), (), frozenset())
        args = expr.args if type(expr) is Mul else (expr,)
        if not args or (type(expr) is Mul and len(args) < 2):
            raise _Decline
        coeff = 1
        if type(args[0]) in _NUM:
            coeff = number(args[0])
            args = args[1:]
            if coeff in (0, 1) or (len(args) == 1 and type(args[0]) is Add):
                raise _Decline
        if not args or not _ordered(args):
            raise _Decline
        factors, children, seen, support = [], [], set(), set()
        for a in args:
            if plain(a):
                b, p = a, 1
            elif type(a) is Pow:
                b, ex = a.args
                if not plain(b) or type(ex) not in _NUM or not ex.is_Integer or ex < 2:
                    raise _Decline
                p = int(ex)
            elif type(a) is Add and type(expr) is Mul:
                if a in seen:
                    raise _Decline
                seen.add(a)
                child = body(a)
                children.append(child)
                support.update(child.support)
                continue
            else:
                raise _Decline
            if b in seen:
                raise _Decline
            seen.add(b)
            support.add(b)
            factors.append(Factor(b, p, a))
        return Term(expr, coeff, tuple(factors), tuple(children),
                    args, frozenset(support))

    def body(expr):
        if id(expr) in memo:
            return memo[id(expr)]
        if type(expr) is Add:
            args = expr.args
            if len(args) < 2:
                raise _Decline
            first = int(type(args[0]) in _NUM)
            if (first and not args[0]) or not _ordered(args[first:]):
                raise _Decline
        else:
            args = (expr,)
            first = int(type(expr) in _NUM)
        terms, seen, support, child_support = [], set(), set(), set()
        for i, a in enumerate(args):
            if type(a) in _NUM and i >= first:
                raise _Decline
            t = term(a)
            if type(expr) is Add and (not t.coefficient or t.key in seen):
                raise _Decline
            seen.add(t.key)
            support.update(t.support)
            for child in t.children:
                child_support.update(child.support)
            terms.append(t)
        if type(expr) is Add and not support:
            raise _Decline
        result = Body(expr, tuple(terms), frozenset(support), frozenset(child_support))
        memo[id(expr)] = result
        return result

    try:
        return body(source)
    except _Decline:
        return None


class Receiver:
    """Private projection and demand-created exact collision index for a Body."""
    __slots__ = ('body', 'postings', 'key_index', 'keys', 'positions')

    def __init__(self, body):
        self.body = body
        self.postings = self.key_index = self.keys = None
        self.positions = ()

    def project(self, keys):
        keys = keys & self.body.support
        if keys != self.keys:
            self.keys = keys
            if not keys:
                self.positions = ()
            else:
                if self.postings is None:
                    postings = defaultdict(list)
                    for i, t in enumerate(self.body.terms):
                        for b in t.support:
                            postings[b].append(i)
                    self.postings = {k: tuple(v) for k, v in postings.items()}
                self.positions = tuple(sorted({i for k in keys for i in self.postings[k]}))
        return self.positions

    def lookup(self, key):
        if self.key_index is None:
            self.key_index = {t.key: i for i, t in enumerate(self.body.terms)}
        return self.key_index.get(key)


def _anchored(body, keys):
    """Certificate for partial child sums under *ordered* numeric substitution.

    All nonconstant root contributions have distinct nonempty unassigned
    monomials in variables outside the entire nested-child alphabet.
    Each has at most one child; that child is a flat polynomial. Such
    an anchor cannot disappear, be produced by a child, or merge with
    a different anchor. A coefficient Add cannot become a lone Add at
    the parent; if it collapses to a single monomial at an intermediate
    step it remains a monomial (or zero) after more numeric replacements.
    Thus each parent term evolves independently, and normalizing each
    coefficient once yields the same ordinary structure as the whole
    sequential operation, not merely the same expanded polynomial.
    """
    excluded = keys | body.child_support
    seen = set()
    for t in body.terms:
        if not t.key:
            continue
        if len(t.children) > 1 or any(c.child_support for c in t.children):
            return False
        anchor = tuple(f.source for f in t.factors if f.base not in excluded)
        if not anchor or anchor in seen:
            return False
        seen.add(anchor)
    return True


@dataclass(frozen=True, slots=True)
class Contribution:
    coefficient: int | Fraction
    factors: tuple

    def materialize(self):
        v, key = self.coefficient, self.factors
        if not v or not key:
            return Rational(v)
        if v == 1:
            return Mul._from_args(key, is_commutative=True)
        return Mul._from_args((Rational(v),) + key, is_commutative=True)


def collect(d, key, value):
    """Exact Add.merge primitive; all keys are normalized, values exact."""
    if value:
        value += d.get(key, 0)
        if value:
            d[key] = value
        else:
            del d[key]


class Delta:
    """Certified normalized Add delta; only materialize at a consumer."""
    __slots__ = ('body', 'removed', 'incoming', 'constant', '_ordinary')

    def __init__(self, body, removed, incoming, constant):
        self.body = body
        self.removed = frozenset(removed)
        self.incoming = tuple(incoming.items())
        self.constant = constant
        self._ordinary = None

    def materialize(self):
        if self._ordinary is None:
            roots = self.body.terms
            first = int(not roots[0].key)
            new = [Contribution(v, k).materialize() for k, v in self.incoming]
            # For sparse additions, preserve already sorted unchanged runs.
            # Use filtered source positions to insert new ordinary expressions.
            if len(new) * 8 <= len(roots) and len(self.removed) < len(roots) // 2:
                new.sort(key=_ORDER)
                positions = defaultdict(list)
                for a in new:
                    lo, hi = first, len(roots)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if Basic.compare(roots[mid].source, a) < 0:
                            lo = mid + 1
                        else:
                            hi = mid
                    positions[lo].append(a)
                out = []
                pos = first
                for i in sorted(self.removed | positions.keys()):
                    out.extend(t.source for t in roots[pos:i])
                    out.extend(positions.get(i, ()))
                    pos = i + int(i in self.removed)
                out.extend(t.source for t in roots[pos:])
            else:
                out = [roots[i].source for i in range(first, len(roots))
                       if i not in self.removed]
                out.extend(new)
                out.sort(key=_ORDER)
            if self.constant:
                out.insert(0, Rational(self.constant))
            self._ordinary = Add._from_args(tuple(out), is_commutative=True)
        return self._ordinary


def _merge(receiver, changed, incoming, distinct=False):
    """One normalized Add merge, preserving exact canonical key spelling.

    incoming belongs to this call. If distinct outer anchors were certified,
    different source terms cannot collide even during intermediate subs;
    otherwise check retained keys before removing or updating terms.
    """
    body = receiver.body
    terms = body.terms
    first = int(not terms[0].key)
    constant = (terms[0].coefficient if first and 0 not in changed else 0)
    constant += incoming.pop((), 0)
    removed = set(changed)
    retained = len(terms) - first - sum(i >= first for i in removed)
    if retained and not distinct:
        dead = []
        for k, v in incoming.items():
            i = receiver.lookup(k)
            if i is not None and i not in removed:
                removed.add(i)
                v += terms[i].coefficient
                if v:
                    incoming[k] = v
                else:
                    dead.append(k)
        for k in dead:
            del incoming[k]
    live = len(terms) - first - sum(i >= first for i in removed)
    if live + len(incoming) + bool(constant) <= 1:
        if live:
            t = next(t for i, t in enumerate(terms) if i >= first and i not in removed)
            return Contribution(t.coefficient, t.key)
        if incoming:
            k, v = next(iter(incoming.items()))
            return Contribution(v, k)
        return Contribution(constant, ())
    return Delta(body, removed, incoming, constant)


def _merge_powers(factors):
    """A collapsed flat child can introduce duplicate bases; coalesce powers.

    Only exact positive Symbol powers can reach this path. Borrow an original
    factor for a base occurring once, rather than reconstruct every power.
    """
    d = {}
    for a in factors:
        b, p = (a, 1) if type(a) is Symbol else (a.base, int(a.exp))
        old = d.get(b)
        d[b] = (p, a) if old is None else (old[0] + p, None)
    out = [a if a is not None else Pow(b, p) for b, (p, a) in d.items()]
    out.sort(key=_ORDER)
    return tuple(out)


class Session:
    """Retain only source-derived bodies, receiver indices and the last view."""
    __slots__ = ('source', 'body', 'attempted', 'receivers', 'keys', 'kind',
                 'last_path')

    def __init__(self, source):
        self.source = source
        self.body = None
        self.attempted = False
        self.receivers = {}
        self.keys = None
        self.kind = None
        self.last_path = None

    def _receiver(self, body):
        result = self.receivers.get(body)
        if result is None:
            result = self.receivers[body] = Receiver(body)
        return result

    def run(self, mapping, **kwargs):
        values = _rules(mapping, kwargs)
        if values is None:
            self.last_path = 'legacy'
            return self.source.subs(mapping, **kwargs)
        if not self.attempted:
            self.body = acquire(self.source)
            self.attempted = True
        if self.body is None:
            self.last_path = 'legacy'
            return self.source.subs(mapping)
        body = self.body
        keys = frozenset(values) & body.support
        if keys != self.keys:
            self.keys = keys
            if not keys:
                self.kind = 'miss'
            elif body.child_support <= keys:
                self.kind = 'strict'
            elif _anchored(body, keys):
                self.kind = 'anchored'
            else:
                self.kind = 'legacy'
        self.last_path = self.kind
        if self.kind == 'legacy':
            return self.source.subs(mapping)
        if self.kind == 'miss':
            return self.source

        # Current-map memo only. Never retain results indexed by past values.
        memo = {}

        def evaluate(b):
            r = self._receiver(b)
            affected = r.project(keys)
            if not affected:
                return b.source
            incoming = {}
            for i in affected:
                t = b.terms[i]
                v, factors = term_value(t)
                collect(incoming, factors, v)
            return _merge(r, affected, incoming,
                          distinct=b is body and self.kind == 'anchored')

        def term_value(t):
            v = t.coefficient
            rest = []
            for f in t.factors:
                n = values.get(f.base, _MISSING)
                if n is _MISSING:
                    rest.append(f.source)
                elif not n:
                    return 0, ()
                elif n != 1:
                    v *= n if f.power == 1 else n ** f.power
            tail = []
            rejoin = False
            for child in t.children:
                a = memo.get(child, _MISSING)
                if a is _MISSING:
                    a = memo[child] = evaluate(child)
                if isinstance(a, Contribution):
                    v *= a.coefficient
                    if not v:
                        return 0, ()
                    if a.factors:
                        rest.extend(a.factors)
                        rejoin = True
                else:
                    tail.append(a.materialize() if isinstance(a, Delta) else a)
            # In strict all child results are numeric. In anchored every
            # surviving child is the only nonflat factor, and has its own
            # canonical Add shape. A collapsed flat child needs power merge.
            if rejoin:
                rest = list(_merge_powers(rest))
            return v, tuple(rest + tail)

        result = evaluate(body)
        return result.materialize() if isinstance(result, (Contribution, Delta)) else result
