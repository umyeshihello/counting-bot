"""A small tracing JIT for expression trees: SSA IR, optimizer, register allocator, x86-64 encoder.

The interpreter evaluates a new shape first. The second time, it records the kind of every result: whole number,
fraction or double. Compiler then emits straight-line code for exactly those kinds. Guards check
every assumption (kinds, overflow, domains). If one fails the code gives up ("bails") and the
interpreter answers, so native code never changes a result. Literals are parameters, so 3+4 and
8+9 share code.

Compiled traces are real Python builtins that take the literals as ints. templates maps the text of an
expression, minus its numbers, straight to its traces, so a repeated shape is never parsed again.

Exact values are 64-bit fractions n/d in lowest terms with d > 0.
"""
import ctypes
import logging
import math
import mmap
import operator
import platform
import re
import struct
import subprocess
import sys
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from typing import NamedTuple

log = logging.getLogger("counting.jit")
MAX_SHAPES = 256
MAX_TRACES = 4  # different kind combinations per shape
MAX_TEMPLATES = 1024
HOT = 2  # compile a shape the second time it is interpreted: one-off messages aren't worth it
# Python 3.12 made None and True immortal, so native code may return them without counting references.
SUPPORTED = (platform.machine() == "x86_64" and sys.platform == "linux" and
             sys.implementation.name == "cpython" and sys.version_info >= (3, 12))

MIN, MAX = -2**63, 2**63 - 1
EXACT = 2**53  # whole numbers up to here are exact as doubles


# Expression trees. These are tuples so that they hash quickly.

class Num(NamedTuple):
    value: Fraction


class Const(NamedTuple):
    value: float


class Slot(NamedTuple):
    """A literal whose value was moved out, by shape()."""
    whole: bool


class Op(NamedTuple):
    name: str
    args: tuple[Node, ...]


type Node = Num | Const | Slot | Op

# The libm behind Python's math module, called directly so that results are bit-identical.
LIBM_NAMES = ["acos", "acosh", "asin", "asinh", "atan", "atanh", "cbrt", "cos", "cosh", "exp", "expm1",
              "log", "log1p", "log2", "sin", "sinh", "tan", "tanh"]
LIBM: dict[str, tuple[Callable[..., float], int]] = {}
if SUPPORTED:
    _libm = ctypes.CDLL("libm.so.6")
    for _name, _n in [(x, 1) for x in LIBM_NAMES] + [("pow", 2), ("atan2", 2)]:
        _fn = getattr(_libm, _name)
        _fn.restype, _fn.argtypes = ctypes.c_double, [ctypes.c_double] * _n
        LIBM[_name] = (_fn, ctypes.cast(_fn, ctypes.c_void_p).value or 0)


class Table(NamedTuple):
    values: list[int]
    data: ctypes.Array[ctypes.c_int64]
    address: int


def _table(values: list[int]) -> Table:
    data = (ctypes.c_int64 * len(values))(*values)
    return Table(values, data, ctypes.addressof(data))


_fibs = [0, 1]
while _fibs[-1] + _fibs[-2] <= MAX:
    _fibs.append(_fibs[-1] + _fibs[-2])
FACTORIALS, FIBS = _table([math.factorial(n) for n in range(21)]), _table(_fibs)


class Unsupported(Exception):
    """This trace is left to the interpreter."""


def kind(v: Fraction | float) -> str:
    """i: whole, q: fraction, f: double, F: double too big to be a near-integer, B: over 64 bits."""
    if isinstance(v, float):
        return "f" if abs(v) < 1e15 else "F"
    if not (MIN < v.numerator <= MAX and v.denominator <= MAX):
        return "B"
    return "i" if v.denominator == 1 else "q"


# ---------------------------------------------------------------- IR and optimizer

class Ins:
    """One SSA value or guard.

    type is "i" (whole number, bounded by lo..hi), "f" (double) or "" (no result). imm, tag and data
    hold a constant, slot, mode or address; a comparison or function name; and the bytes of a double.
    """

    __slots__ = ("args", "check", "data", "hi", "imm", "last", "live", "lo", "loc", "op", "tag", "type")

    def __init__(self, op: str, args: tuple[Ins, ...], type: str, imm: int = 0, tag: str = "", data: bytes = b"", lo: int = 0,
                 hi: int = 0, check: bool = False) -> None:
        self.op, self.args, self.type, self.imm, self.tag, self.data = op, args, type, imm, tag, data
        self.lo, self.hi, self.check = lo, hi, check
        self.last, self.live = -1, False
        self.loc: int | Mem | None = None


CMP: dict[str, Callable[[float, float], bool]] = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "ge": operator.ge, "gt": operator.gt, "le": operator.le}


FOLD1: dict[str, Callable[[float], float]] = {"fabs": abs, "fneg": operator.neg, "fsqrt": math.sqrt}
FOLD2: dict[str, Callable[[float, float], float]] = {
    "fadd": operator.add, "fsub": operator.sub, "fmul": operator.mul, "fdiv": operator.truediv, "fmin": min, "fmax": max}
ROUND: tuple[Callable[[float], int], ...] = (round, math.floor, math.ceil, math.trunc)  # by SSE4.1 rounding mode


class Graph:
    """Builds straight-line SSA and optimizes on the way in: constant folding, value numbering,
    algebraic identities, and range analysis that drops overflow checks and guards."""

    def __init__(self) -> None:
        self.code: list[Ins] = []
        self.seen: dict[tuple[object, ...], Ins] = {}

    def ins(self, op: str, *args: Ins, type: str = "i", imm: int = 0, tag: str = "", data: bytes = b"", lo: int = MIN,
            hi: int = MAX, check: bool = False) -> Ins:
        key = (op, *map(id, args), imm, tag, data)
        v = self.seen.get(key)
        if v is None:
            v = self.seen[key] = Ins(op, args, type, imm, tag, data, max(lo, MIN), min(hi, MAX), check)
            if op not in ("int", "float", "param"):
                self.code.append(v)
        return v

    # whole numbers

    def num(self, n: int) -> Ins:
        if not MIN <= n <= MAX:
            raise Unsupported("constant overflow")
        return self.ins("int", imm=n, lo=n, hi=n)

    def param(self, i: int, lo: int) -> Ins:
        return self.ins("param", imm=i, lo=lo)

    def arith(self, op: str, a: Ins, b: Ins, lo: int, hi: int) -> Ins:
        if lo == hi:
            return self.num(lo)
        if hi < MIN or lo > MAX:
            raise Unsupported("always overflows")
        return self.ins(op, a, b, lo=lo, hi=hi, check=lo < MIN or hi > MAX)

    def add(self, a: Ins, b: Ins) -> Ins:
        if a.op == "int" or (b.op != "int" and id(a) > id(b)):
            a, b = b, a
        return a if b.imm == 0 and b.op == "int" else self.arith("add", a, b, a.lo + b.lo, a.hi + b.hi)

    def sub(self, a: Ins, b: Ins) -> Ins:
        if a is b:
            return self.num(0)
        return a if b.op == "int" and b.imm == 0 else self.arith("sub", a, b, a.lo - b.hi, a.hi - b.lo)

    def mul(self, a: Ins, b: Ins) -> Ins:
        if a.op == "int" or (b.op != "int" and id(a) > id(b)):
            a, b = b, a
        if b.op == "int" and b.imm in (0, 1, 2):
            return b if b.imm == 0 else a if b.imm == 1 else self.add(a, a)
        ends = [x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
        lo = 0 if a is b and a.lo < 0 else min(ends)
        return self.arith("mul", a, b, lo, max(ends))

    def neg(self, a: Ins) -> Ins:
        return a.args[0] if a.op == "neg" else self.num(-a.lo) if a.lo == a.hi else \
            self.ins("neg", a, lo=-a.hi, hi=-a.lo, check=a.lo == MIN)

    def abs(self, a: Ins) -> Ins:
        if a.lo >= 0:
            return a
        return self.neg(a) if a.hi <= 0 else self.ins("abs", a, lo=0, hi=max(-a.lo, a.hi), check=a.lo == MIN)

    def sign_bits(self, a: Ins) -> Ins:
        """-1 if a < 0 else 0"""
        return self.num(0) if a.lo >= 0 else self.num(-1) if a.hi < 0 else self.ins("sar63", a, lo=-1, hi=0)

    def bit_and(self, a: Ins, b: Ins) -> Ins:
        if any(x.op == "int" and x.imm == 0 for x in (a, b)):
            return self.num(0)
        return self.ins("and", a, b, lo=0 if max(a.lo, b.lo) >= 0 else MIN)

    def bit_or(self, a: Ins, b: Ins) -> Ins:
        return self.ins("or", a, b)

    def divrem(self, p: Ins, q: Ins) -> tuple[Ins, Ins]:
        """Truncating division. The caller excludes q == 0 and MIN / -1."""
        if q.op == "int" and q.imm == 1:
            return p, self.num(0)
        if p.lo == p.hi and q.lo == q.hi:
            t = abs(p.lo) // abs(q.lo) * (1 if (p.lo < 0) == (q.lo < 0) else -1)
            return self.num(t), self.num(p.lo - t * q.lo)
        big, m = max(-p.lo, p.hi), max(-q.lo, q.hi) - 1
        if p.lo >= 0 and q.lo > 0:
            d = self.ins("divrem", p, q, lo=p.lo // q.hi, hi=p.hi // q.lo)
            return d, self.ins("rem", d, lo=0, hi=min(p.hi, m))
        d = self.ins("divrem", p, q, lo=-big, hi=big)
        return d, self.ins("rem", d, lo=0 if p.lo >= 0 else -m, hi=m)

    def gcd(self, a: Ins, b: Ins) -> Ins:
        """For a, b >= 0"""
        if a.lo == a.hi and b.lo == b.hi:
            return self.num(math.gcd(a.lo, b.lo))
        if any(x.op == "int" and x.imm == 1 for x in (a, b)):
            return self.num(1)
        both = a.lo > 0 and b.lo > 0
        return self.ins("gcd", a, b, lo=int(a.lo > 0 or b.lo > 0), hi=(min if both else max)(a.hi, b.hi))

    def ipow(self, a: Ins, e: Ins) -> Ins:
        if a.op == "int" and a.imm == 1:
            return a
        return self.ins("ipow", a, e, lo=MIN if a.lo < 0 else int(a.lo > 0))

    def table(self, table: Table, i: Ins) -> Ins:
        values = table.values
        self.guard("ge", i, self.num(0))
        self.guard("lt", i, self.num(len(values)))
        return self.num(values[i.lo]) if i.lo == i.hi else self.ins("table", i, imm=table.address, lo=values[0], hi=values[-1])

    def known(self, cc: str, a: Ins, b: Ins) -> bool | None:
        """The comparison's result if ranges decide it, else None."""
        if a is b:
            return cc in ("eq", "ge", "le")
        if a.lo == a.hi and b.lo == b.hi:
            return CMP[cc](a.lo, b.lo)
        if a.hi < b.lo:
            return cc in ("ne", "lt", "le")
        if a.lo > b.hi:
            return cc in ("ne", "gt", "ge")
        if a.lo >= b.hi and cc in ("ge", "lt"):
            return cc == "ge"
        if a.hi <= b.lo and cc in ("le", "gt"):
            return cc == "le"
        return None

    def guard(self, cc: str, a: Ins, b: Ins) -> None:
        """Bail unless a cc b. Later code may rely on it, so ranges get tighter."""
        k = self.known(cc, a, b)
        if k is False:
            raise Unsupported("guard always fails")
        if k:
            return
        self.ins("guard", a, b, tag=cc, type="")
        if cc == "ne" and b.lo == b.hi:
            a.lo += a.lo == b.lo
            a.hi -= a.hi == b.lo
        elif cc == "ge":
            a.lo = max(a.lo, b.lo)
        elif cc == "lt":
            a.hi = min(a.hi, b.hi - 1)

    def select(self, cc: str, a: Ins, b: Ins, x: Ins, y: Ins) -> Ins:
        """x if a cc b else y"""
        k = self.known(cc, a, b)
        if k is not None or x is y:
            return y if k is False else x
        return self.ins("select", a, b, x, y, tag=cc, lo=min(x.lo, y.lo), hi=max(x.hi, y.hi))

    # doubles

    def dbl(self, x: float) -> Ins:
        if x != x or abs(x) == math.inf:
            raise Unsupported("constant is not finite")
        return self.ins("float", data=struct.pack("<d", x), type="f")

    @staticmethod
    def constant(v: Ins) -> float | None:
        return float(struct.unpack("<d", v.data)[0]) if v.op == "float" else None

    def fbin(self, op: str, a: Ins, b: Ins) -> Ins:
        x, y = self.constant(a), self.constant(b)
        if x is not None and y is not None:
            if op == "fdiv" and y == 0:
                raise Unsupported("division by zero")
            return self.dbl(FOLD2[op](x, y))
        if y == 1 and op in ("fmul", "fdiv"):
            return a
        if op == "fdiv" and y and math.frexp(y)[0] in (.5, -.5) and 1e-300 < abs(y) < 1e300:
            op, b = "fmul", self.dbl(1 / y)  # exact for powers of two
        if op in ("fadd", "fmul") and id(a) > id(b):
            a, b = b, a
        return self.ins(op, a, b, type="f")

    def fun(self, op: str, a: Ins, imm: int = 0) -> Ins:
        x = self.constant(a)
        if x is not None:
            if op == "fsqrt" and x < 0:
                raise Unsupported("domain")
            return self.dbl(float(ROUND[imm](x)) if op == "fround" else FOLD1[op](x))
        if op == "fabs" and a.op in ("fabs", "fneg"):
            return self.fun("fabs", a.args[0]) if a.op == "fneg" else a
        return self.ins(op, a, imm=imm, type="f")

    def call(self, name: str, *args: Ins) -> Ins:
        xs = [self.constant(a) for a in args]
        if None not in xs:
            return self.dbl(LIBM[name][0](*xs))
        return self.ins("call", *args, tag=name, type="f")

    def to_float(self, a: Ins) -> Ins:
        """For |a| <= EXACT"""
        return self.dbl(float(a.lo)) if a.lo == a.hi else self.ins("i2f", a, type="f")

    def to_int(self, a: Ins, bound: int) -> Ins:
        """For whole doubles within the bound"""
        x = self.constant(a)
        return self.num(int(x)) if x is not None else self.ins("f2i", a, lo=-bound, hi=bound)

    def small(self, a: Ins) -> None:
        """Bail unless a converts to a double exactly."""
        if a.lo < -EXACT or a.hi > EXACT:
            self.ins("small", a, type="")
            a.lo, a.hi = max(a.lo, -EXACT), min(a.hi, EXACT)

    def fguard(self, cc: str, a: Ins, b: Ins) -> None:
        """Bail unless a < b (lt) or a >= b (ge). NaN always bails."""
        x, y = self.constant(a), self.constant(b)
        if x is not None and y is not None:
            if not CMP[cc](x, y):
                raise Unsupported("guard always fails")
            return
        self.ins("fguard", a, b, tag=cc, type="")

    def finish(self, *results: Ins) -> list[Ins]:
        """Drop everything that no guard or result needs."""
        end = Ins("ret", results, "")
        self.code.append(end)
        for v in reversed(self.code):
            if not v.type:
                v.live = True
            if v.live:
                for a in v.args:
                    a.live = True
        self.code = [v for v in self.code if v.live]
        return self.code


# ---------------------------------------------------------------- expression tree -> IR

class Exact(NamedTuple):
    n: Ins
    d: Ins


type Value = Exact | Ins


class Compiler:
    def __init__(self, shape: Node, kinds: Iterable[str]) -> None:
        self.g, self.kinds, self.slots = Graph(), iter(kinds), 0
        v = self.node(shape)
        self.code = self.g.finish(*v) if isinstance(v, Exact) else self.g.finish(v)

    def node(self, tree: Node) -> Value:
        """An Exact, or a double Ins."""
        g = self.g
        if isinstance(tree, Num):
            raise TypeError("literals must be moved out by shape()")
        if isinstance(tree, Slot):
            slot, self.slots = self.slots, self.slots + (1 if tree.whole else 2)
            return Exact(g.param(slot, 0), g.num(1)) if tree.whole else Exact(g.param(slot, 1), g.param(slot + 1, 2))
        if isinstance(tree, Const):
            return g.dbl(tree.value)
        args = [self.node(a) for a in tree.args]
        if tree.name == "neg":
            v = args[0]
            return Exact(g.neg(v.n), v.d) if isinstance(v, Exact) else g.fun("fneg", v)
        if tree.name == "hypot":
            a, b = args
            return self.step("sqrt", self.step("+", self.step("*", a, a), self.step("*", b, b)))
        return self.step(tree.name, *args)

    def step(self, op: str, *args: Value) -> Value:
        k = next(self.kinds)
        if k == "B":
            raise Unsupported("over 64 bits")
        if op in LIBM_NAMES and op not in ("log", "cbrt"):
            return self.snap(self.g.call(op, self.double(args[0])), k)
        fn = METHODS.get(op)
        if fn is None:
            raise Unsupported(op)
        return fn(self, k, *args)

    # ---- helpers ----

    def snap(self, f: Ins, k: str) -> Value:
        """norm() for doubles, given what it returned last time."""
        g = self.g
        size = g.fun("fabs", f)
        if k == "F":
            g.fguard("ge", size, g.dbl(1e15))
            g.fguard("lt", size, g.dbl(sys.float_info.max))
            return f
        g.fguard("lt", size, g.dbl(1e15))
        r = g.fun("fround", f, 0)
        off = g.fun("fabs", g.fbin("fsub", f, r))
        g.fguard("lt" if k == "i" else "ge", off, g.dbl(1e-9))
        if k == "q":
            raise Unsupported("a double cannot become a fraction")
        return self.whole(g.to_int(r, 10**15)) if k == "i" else f

    def whole(self, n: Ins) -> Exact:
        return Exact(n, self.g.num(1))

    def reduced(self, n: Ins, d: Ins, k: str) -> Exact:
        """n/d for d > 0, checked to be whole or not as recorded."""
        g = self.g
        if k == "i":
            t, r = g.divrem(n, d)
            g.guard("eq", r, g.num(0))
            return self.whole(t)
        c = g.gcd(g.abs(n), d)
        return self.is_kind(g.divrem(n, c)[0], g.divrem(d, c)[0], k)

    def is_kind(self, n: Ins, d: Ins, k: str) -> Exact:
        """n/d already in lowest terms"""
        if k not in "iq":
            raise Unsupported("expected a double")
        self.g.guard("eq" if k == "i" else "ne", d, self.g.num(1))
        return self.whole(n) if k == "i" else Exact(n, d)

    def double(self, v: Value) -> Ins:
        if not isinstance(v, Exact):
            return v
        self.g.small(v.n)
        self.g.small(v.d)
        return self.g.fbin("fdiv", self.g.to_float(v.n), self.g.to_float(v.d))

    def integer(self, v: Value) -> Ins:
        """The operand rounded to a whole number, like maths.integer()"""
        return self.fraction(self.op_round("i", v)).n

    @staticmethod
    def fraction(v: Value) -> Exact:
        if not isinstance(v, Exact):
            raise Unsupported("needs an exact operand")
        return v

    def cross(self, a: Exact, b: Exact) -> tuple[Ins, Ins]:
        """a/b as p/q, not reduced, q != 0"""
        self.g.guard("ne", b.n, self.g.num(0))
        return self.g.mul(a.n, b.d), self.g.mul(b.n, a.d)

    def positive(self, p: Ins, q: Ins) -> tuple[Ins, Ins]:
        """p/q with the sign moved to p"""
        g = self.g
        if q.lo > 0:
            return p, q
        return g.select("lt", q, g.num(0), g.neg(p), p), self.nonzero(g.abs(q))

    @staticmethod
    def nonzero(v: Ins) -> Ins:
        v.lo = max(v.lo, 1)
        return v

    def floor_div(self, p: Ins, q: Ins) -> tuple[Ins, Ins]:
        """Floor and remainder for q > 0"""
        g = self.g
        t, r = g.divrem(p, q)
        borrow = g.sign_bits(r)
        rest = g.add(r, g.bit_and(borrow, q))
        rest.lo, rest.hi = max(rest.lo, 0), min(rest.hi, q.hi - 1)
        return g.add(t, borrow), rest

    # ---- operations: (self, recorded kind, *operands) ----

    def linear(self, k: str, a: Value, b: Value, op: Callable[[Ins, Ins], Ins], fop: str) -> Value:
        g = self.g
        if not (isinstance(a, Exact) and isinstance(b, Exact)):
            return self.snap(g.fbin(fop, self.double(a), self.double(b)), k)
        return self.reduced(op(g.mul(a.n, b.d), g.mul(b.n, a.d)), g.mul(a.d, b.d), k)

    def op_add(self, k: str, a: Value, b: Value) -> Value:
        return self.linear(k, a, b, self.g.add, "fadd")

    def op_sub(self, k: str, a: Value, b: Value) -> Value:
        return self.linear(k, a, b, self.g.sub, "fsub")

    def op_mul(self, k: str, a: Value, b: Value) -> Value:
        g = self.g
        if not (isinstance(a, Exact) and isinstance(b, Exact)):
            return self.snap(g.fbin("fmul", self.double(a), self.double(b)), k)
        return self.reduced(g.mul(a.n, b.n), g.mul(a.d, b.d), k)

    def op_div(self, k: str, a: Value, b: Value) -> Value:
        g = self.g
        if not (isinstance(a, Exact) and isinstance(b, Exact)):
            return self.snap(g.fbin("fdiv", self.double(a), self.double(b)), k)
        p, q = self.cross(a, b)
        if k == "i":
            if q.lo < 0:
                g.guard("ne", p, g.num(MIN))
            return self.reduced(p, q, k)
        return self.reduced(*self.positive(p, q), k)

    def op_floordiv(self, k: str, a: Value, b: Value) -> Value:
        return self.whole(self.floor_div(*self.positive(*self.cross(self.fraction(a), self.fraction(b))))[0])

    def op_mod(self, k: str, a: Value, b: Value) -> Value:
        g = self.g
        p, q = self.cross(self.whole(self.integer(a)), self.whole(self.integer(b)))
        rest = self.floor_div(*self.positive(p, q))[1]
        return self.whole(g.select("lt", q, g.num(0), g.neg(rest), rest))

    def op_pow(self, k: str, a: Value, e: Value) -> Value:
        g = self.g
        if not (isinstance(a, Exact) and isinstance(e, Exact) and e.d.hi == 1):
            return self.snap(g.call("pow", self.double(a), self.double(e)), k)
        zero, one, count = g.num(0), g.num(1), g.abs(e.n)
        n, d = g.ipow(a.n, count), g.ipow(a.d, count)
        if e.n.lo < 0:  # the exponent may be negative: maybe flip the fraction
            g.guard("ne", g.select("lt", e.n, zero, n, one), zero)
            up = g.select("lt", n, zero, g.neg(d), d)
            n, d = g.select("lt", e.n, zero, up, n), g.select("lt", e.n, zero, g.abs(n), d)
        return self.is_kind(n, d, k)

    def root(self, k: str, v: Value, f: Callable[[Ins], Ins], power: Callable[[Ins], Ins]) -> Value:
        g = self.g
        if k == "i" or not isinstance(v, Exact) or v.d.hi == 1:
            return self.snap(f(self.double(v)), k)  # a whole root survives rounding
        approx = f(self.double(v))
        parts, errors = [], []
        for x in v:
            r = g.to_int(g.fun("fround", f(g.to_float(x)), 0), 2**27)
            parts.append(r)
            errors.append(g.sub(power(r), x))
        if k == "q":
            for e in errors:
                g.guard("eq", e, g.num(0))
            return Exact(*parts)
        g.guard("ne", g.bit_or(*errors), g.num(0))
        return self.snap(approx, k)

    def op_sqrt(self, k: str, v: Value) -> Value:
        g = self.g
        if isinstance(v, Exact):
            g.guard("ge", v.n, g.num(0))
        return self.root(k, v, lambda x: g.fun("fsqrt", x), lambda r: g.mul(r, r))

    def op_cbrt(self, k: str, v: Value) -> Value:
        g = self.g

        def cube(r: Ins) -> Ins:
            g.guard("lt", r, g.num(2**20))
            g.guard("ge", r, g.num(-2**20))
            return g.mul(g.mul(r, r), r)
        return self.root(k, v, lambda x: g.call("cbrt", x), cube)

    def log_base(self, k: str, v: Value, base: float) -> Value:
        return self.snap(self.g.fbin("fdiv", self.g.call("log", self.double(v)), self.g.dbl(math.log(base))), k)

    def op_atan2(self, k: str, a: Value, b: Value) -> Value:
        return self.snap(self.g.call("atan2", self.double(a), self.double(b)), k)

    def op_radians(self, k: str, v: Value) -> Value:
        return self.snap(self.g.fbin("fmul", self.double(v), self.g.dbl(math.pi / 180)), k)

    def op_fact(self, k: str, v: Value) -> Value:
        return self.whole(self.g.table(FACTORIALS, self.integer(v)))

    def op_gamma(self, k: str, v: Value) -> Value:
        if not isinstance(v, Exact) or v.d.hi != 1:
            raise Unsupported("gamma of a fraction")
        return self.whole(self.g.table(FACTORIALS, self.g.sub(v.n, self.g.num(1))))

    def op_fib(self, k: str, v: Value) -> Value:
        return self.whole(self.g.table(FIBS, self.integer(v)))

    def op_gcd(self, k: str, a: Value, b: Value) -> Value:
        g = self.g
        return self.whole(g.gcd(g.abs(self.integer(a)), g.abs(self.integer(b))))

    def op_lcm(self, k: str, a: Value, b: Value) -> Value:
        g = self.g
        x, y = self.integer(a), self.integer(b)
        c = g.gcd(g.abs(x), g.abs(y))
        g.guard("ne", c, g.num(0))
        return self.whole(g.mul(g.divrem(x, c)[0], y))

    def op_abs(self, k: str, v: Value) -> Value:
        return Exact(self.g.abs(v.n), v.d) if isinstance(v, Exact) else self.snap(self.g.fun("fabs", v), k)

    def op_sign(self, k: str, v: Value) -> Value:
        g = self.g
        if isinstance(v, Exact):
            zero = g.num(0)
            return self.whole(g.select("eq", v.n, zero, zero, g.select("lt", v.n, zero, g.num(-1), g.num(1))))
        x = g.constant(v)  # doubles are never 0 here: norm() makes 0 exact
        return self.whole(g.num(1 if x > 0 else -1) if x is not None else
                          g.bit_or(g.sign_bits(g.ins("bits", v)), g.num(1)))

    def rounding(self, v: Value, mode: int, exact: Callable[[Ins, Ins], Ins]) -> Value:
        g = self.g
        if isinstance(v, Exact):
            return v if v.d.hi == 1 else self.whole(exact(v.n, v.d))
        r = g.fun("fround", v, mode)
        g.fguard("lt", g.fun("fabs", r), g.dbl(float(EXACT)))
        return self.whole(g.to_int(r, EXACT))

    def op_floor(self, k: str, v: Value) -> Value:
        return self.rounding(v, 1, lambda n, d: self.floor_div(n, d)[0])

    def op_ceil(self, k: str, v: Value) -> Value:
        return self.rounding(v, 2, lambda n, d: self.g.neg(self.floor_div(self.g.neg(n), d)[0]))

    def op_trunc(self, k: str, v: Value) -> Value:
        return self.rounding(v, 3, lambda n, d: self.g.divrem(n, d)[0])

    def op_round(self, k: str, v: Value) -> Value:
        g = self.g
        if not isinstance(v, Exact):  # add just under a half, away from zero, then truncate
            half = g.dbl(math.nextafter(.5, 0))
            x = g.constant(v)
            if x is None:
                half = g.ins("copysign", half, v, type="f")
            elif x < 0:
                half = g.fun("fneg", half)
            return self.rounding(g.fbin("fadd", v, half), 3, g.sub)  # never exact, so g.sub is unused

        def exact(n: Ins, d: Ins) -> Ins:
            r = g.divrem(g.add(g.mul(g.abs(n), g.num(2)), d), g.mul(d, g.num(2)))[0]
            return g.select("lt", n, g.num(0), g.neg(r), r)
        return self.rounding(v, 0, exact)

    def pick(self, k: str, a: Value, b: Value, cc: str, fop: str) -> Value:
        g = self.g
        if isinstance(a, Ins) and isinstance(b, Ins):
            return self.snap(g.fbin(fop, a, b), k)
        a, b = self.fraction(a), self.fraction(b)
        p, q = g.mul(b.n, a.d), g.mul(a.n, b.d)
        return self.is_kind(g.select(cc, p, q, b.n, a.n), g.select(cc, p, q, b.d, a.d), k)

    def op_min(self, k: str, a: Value, b: Value) -> Value:
        return self.pick(k, a, b, "lt", "fmin")

    def op_max(self, k: str, a: Value, b: Value) -> Value:
        return self.pick(k, a, b, "gt", "fmax")


METHODS: dict[str, Callable[..., Value]] = {name[3:]: fn for name, fn in vars(Compiler).items() if name.startswith("op_")}
METHODS |= {"+": Compiler.op_add, "-": Compiler.op_sub, "*": Compiler.op_mul, "/": Compiler.op_div,
            "//": Compiler.op_floordiv, "%": Compiler.op_mod, "^": Compiler.op_pow}


def _log(base: float) -> Callable[[Compiler, str, Value], Value]:
    return lambda self, k, v: self.log_base(k, v, base)


METHODS |= {"ln": _log(math.e), "log": _log(math.e)} | {f"log{n}": _log(n) for n in range(3, 11)}


# ---------------------------------------------------------------- registers and machine code

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 = range(16)
SAVED = (RBP, R12, R13, R14, R15)  # survive calls
FREE = (RCX, RSI, R8, R9, R10)
# Scratch, never allocated: rax, rdx, rdi, r11, xmm14, xmm15. rbx points to the trace's buffer: 2 results, then literals.


class Mem(NamedTuple):
    base: int
    disp: int


class Pool(NamedTuple):
    """A constant stored after the code"""
    data: bytes


type Loc = int | Mem | Pool  # an int is a register
CC = {"eq": 4, "ne": 5, "lt": 12, "ge": 13, "le": 14, "gt": 15}
FLIP = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le"}
SIGN, MAGNITUDE = Pool(struct.pack("<QQ", 1 << 63, 1 << 63)), Pool(struct.pack("<QQ", 2**63 - 1, 2**63 - 1))
FBIN = {"fadd": 0x58, "fmul": 0x59, "fsub": 0x5C, "fmin": 0x5D, "fdiv": 0x5E, "fmax": 0x5F}


class Assembler:
    """Emits PyObject *f(PyObject *self, PyObject *const *args, Py_ssize_t nargs)."""

    def __init__(self, code: list[Ins], params: int, buffer: int) -> None:
        self.code, self.out = code, bytearray()
        self.bails: list[int] = []
        self.pool_refs: list[tuple[int, bytes, int]] = []
        self.slots = 0
        self.used: set[int] = set()
        self.allocate()
        saved = sorted({RBX, R12} | self.used & set(SAVED) if params else {RBX} | self.used & set(SAVED))
        frame = self.slots * 8
        if (len(saved) * 8 + frame) % 16 != 8:
            frame += 8  # calls need rsp aligned to 16

        def leave() -> None:
            if frame:
                self.op(0x81, 0, RSP, imm=struct.pack("<i", frame))
            for r in reversed(saved):
                self.raw(b"\x41" * (r > 7) + bytes([0x58 + (r & 7)]))

        for r in saved:
            self.raw(b"\x41" * (r > 7) + bytes([0x50 + (r & 7)]))
        if frame:
            self.op(0x81, 5, RSP, imm=struct.pack("<i", frame))
        self.op(0x83, 7, RDX, imm=bytes([params]))  # cmp nargs, params
        self.bail_if(5)
        self.address(RBX, buffer)
        if params:
            self.op(0x8B, R12, RSI)
        for k in range(params):
            self.op(0x8B, RDI, Mem(R12, 8 * k))
            self.address(RAX, PY_TO_INT)
            self.raw(b"\xFF\xD0")
            self.op(0x89, RAX, Mem(RBX, 16 + 8 * k))
        for v in code[:-1]:
            getattr(self, "do_" + v.op)(v)
        result = code[-1].args
        if len(result) == 2 and result[1].hi != 1:  # a fraction goes through the buffer
            for k, x in enumerate(result):
                self.load_value(RAX, x)
                self.op(0x89, RAX, Mem(RBX, 8 * k))
            leave()
            self.address(RAX, id(True))
            self.raw(b"\xC3")
        else:
            if result[0].type == "f":
                self.fload(0, self.at(result[0]))
            else:
                self.load_value(RDI, result[0])
            leave()
            self.address(RAX, PY_FROM_FLOAT if result[0].type == "f" else PY_FROM_INT)
            self.raw(b"\xFF\xE0")  # tail call: jmp rax
        for at in self.bails:
            self.patch32(at)
        leave()
        self.address(RAX, id(None))
        self.raw(b"\xC3")
        self.size = len(self.out)
        self.place_pool()

    # ---- register allocation: linear scan over straight-line code ----

    def allocate(self) -> None:
        code = self.code
        for i, v in enumerate(code):
            for a in v.args:
                if v.op != "rem":  # reads rdx right after its divrem, not the quotient
                    a.last = i
        calls = [i for i, v in enumerate(code) if v.op == "call"]
        free = {"i": list(FREE + SAVED), "f": list(range(14))}
        active: list[Ins] = []
        for i, v in enumerate(code):
            for a in [a for a in active if a.last <= i]:
                active.remove(a)
                if isinstance(a.loc, int):
                    free[a.type].append(a.loc)
            if not v.type or v.last < 0:
                continue
            crosses = any(i < c < v.last for c in calls)
            pool = [r for r in free[v.type] if not crosses or (v.type == "i" and r in SAVED)]
            if not pool:
                v.loc = Mem(RSP, self.slots * 8)
                self.slots += 1
                continue
            hint = v.args[0].loc if v.args and v.args[0].type == v.type else None
            whole = v.type == "i"
            reg = hint if isinstance(hint, int) and hint in pool else min(pool, key=lambda r: (whole and r in SAVED, r))
            v.loc = reg
            free[v.type].remove(reg)
            active.append(v)
            if whole:
                self.used.add(reg)

    def at(self, v: Ins) -> Loc:
        """Where a value lives. Whole-number constants live nowhere: see operand()."""
        if v.op == "float":
            return Pool(v.data)
        if v.op == "param":
            return Mem(RBX, 16 + 8 * v.imm)
        if v.loc is None:
            raise ValueError(f"{v.op} has no location")
        return v.loc

    # ---- encoding ----

    def raw(self, data: bytes) -> None:
        self.out += data

    def op(self, opcode: int, reg: int, rm: Loc, w: int = 1, prefix: bytes = b"", imm: bytes = b"",
           index: int | None = None) -> None:
        """[prefix] REX opcode ModRM. rm is a register, Mem or Pool. Opcodes over 0xFF start with 0F."""
        base = rm if isinstance(rm, int) else rm.base if isinstance(rm, Mem) else 0
        rex = w << 3 | (reg > 7) << 2 | ((index or 0) > 7) << 1 | (base > 7)
        self.raw(prefix + (bytes([0x40 | rex]) if rex else b""))
        self.raw(opcode.to_bytes(3 if opcode > 0xFFFF else 2 if opcode > 0xFF else 1, "big"))
        r = (reg & 7) << 3
        if isinstance(rm, int):
            self.raw(bytes([0xC0 | r | (rm & 7)]) + imm)
        elif isinstance(rm, Pool):
            self.raw(bytes([r | 5]))
            self.pool_refs.append((len(self.out), rm.data, len(imm)))
            self.raw(b"\0\0\0\0" + imm)
        elif index is not None:  # [base + index*8]
            self.raw(bytes([0x40 | r | 4, 0xC0 | (index & 7) << 3 | (base & 7), 0]) + imm)
        else:
            short = -128 <= rm.disp < 128
            self.raw(bytes([(0x40 if short else 0x80) | r | (base & 7)]) + (b"\x24" if base & 7 == 4 else b"") +
                     struct.pack("<b" if short else "<i", rm.disp) + imm)

    def patch32(self, at: int) -> None:
        self.out[at:at + 4] = struct.pack("<i", len(self.out) - at - 4)

    def bail_if(self, cc: int) -> None:
        self.raw(bytes([0x0F, 0x80 | cc]))
        self.bails.append(len(self.out))
        self.raw(b"\0\0\0\0")

    def jump(self, opcode: int) -> int:
        """Short forward jump; land() sets the target."""
        self.raw(bytes([opcode, 0]))
        return len(self.out)

    def land(self, at: int) -> None:
        self.out[at - 1] = len(self.out) - at

    def loop_to(self, opcode: int, target: int) -> None:
        self.raw(bytes([opcode, (target - len(self.out) - 2) & 0xFF]))

    def place_pool(self) -> None:
        self.raw(b"\xCC" * (-len(self.out) % 16))
        where: dict[bytes, int] = {}
        for at, data, after in sorted(self.pool_refs, key=lambda r: -len(r[1])):  # 16-byte masks first
            if data not in where:
                where[data] = len(self.out)
                self.raw(data)
            self.out[at:at + 4] = struct.pack("<i", where[data] - at - 4 - after)

    # ---- moves ----

    def load(self, reg: int, src: Loc) -> None:
        if src != reg:
            self.op(0x8B, reg, src)

    def load_value(self, reg: int, v: Ins) -> None:
        """Any whole-number value into a register."""
        if v.op != "int":
            self.load(reg, self.at(v))
            return
        n = v.imm
        if n == 0:
            self.op(0x31, reg, reg, w=0)
        elif 0 < n < 2**32:
            self.raw(b"\x41" * (reg > 7) + bytes([0xB8 + (reg & 7)]) + struct.pack("<I", n))
        elif -2**31 <= n < 0:
            self.op(0xC7, 0, reg, imm=struct.pack("<i", n))
        else:
            self.address(reg, n & 2**64 - 1)

    def address(self, reg: int, n: int) -> None:
        self.raw(bytes([0x49 if reg > 7 else 0x48, 0xB8 + (reg & 7)]) + struct.pack("<Q", n))

    def operand(self, v: Ins, scratch: int = R11) -> Loc:
        """A register or Mem holding v."""
        if v.op == "int":
            self.load_value(scratch, v)
            return scratch
        return self.at(v)

    def store(self, dst: Loc | None, reg: int) -> None:
        if dst is not None and dst != reg:
            self.op(0x89, reg, dst)

    def fload(self, reg: int, src: Loc) -> None:
        if isinstance(src, int):
            if src != reg:
                self.op(0x0F28, reg, src, w=0)
        else:
            self.op(0x0F10, reg, src, w=0, prefix=b"\xF2")

    def fstore(self, dst: Loc | None, reg: int) -> None:
        if isinstance(dst, int):
            self.fload(dst, reg)
        elif dst is not None:
            self.op(0x0F11, reg, dst, w=0, prefix=b"\xF2")

    def target(self, v: Ins, avoid: Loc | None, scratch: int) -> int:
        """Compute straight into v's register unless that would destroy an operand."""
        return v.loc if isinstance(v.loc, int) and v.loc != avoid else scratch

    # ---- whole numbers ----

    def binary(self, v: Ins, opcode: int, digit: int | None, commutes: bool = True) -> None:
        a, b = v.args
        if commutes and b.type == "i" and b.op != "int" and isinstance(v.loc, int) and self.at(b) == v.loc:
            a, b = b, a
        same = a is b
        w = self.target(v, None if same or b.op == "int" else self.at(b), RAX)
        self.load_value(w, a)
        if b.op == "int" and -2**31 <= b.imm < 2**31 and digit is not None:
            short = -128 <= b.imm < 128
            self.op(0x83 if short else 0x81, digit, w, imm=struct.pack("<b" if short else "<i", b.imm))
        else:
            self.op(opcode, w, w if same else self.operand(b))
        if v.check:
            self.bail_if(0)
        self.store(v.loc, w)

    def do_add(self, v: Ins) -> None:
        self.binary(v, 0x03, 0)

    def do_sub(self, v: Ins) -> None:
        self.binary(v, 0x2B, 5, commutes=False)

    def do_mul(self, v: Ins) -> None:
        self.binary(v, 0x0FAF, None)

    def do_and(self, v: Ins) -> None:
        self.binary(v, 0x23, 4)

    def do_or(self, v: Ins) -> None:
        self.binary(v, 0x0B, 1)

    def do_neg(self, v: Ins) -> None:
        w = self.target(v, None, RAX)
        self.load_value(w, v.args[0])
        self.op(0xF7, 3, w)
        if v.check:
            self.bail_if(0)
        self.store(v.loc, w)

    def do_abs(self, v: Ins) -> None:
        x = self.operand(v.args[0])
        self.load(RAX, x)
        self.op(0xF7, 3, RAX)
        if v.check:
            self.bail_if(0)
        self.op(0x0F48, RAX, x)  # cmovs: -x is negative, so keep x
        self.store(v.loc, RAX)

    def do_sar63(self, v: Ins) -> None:
        w = self.target(v, None, RAX)
        self.load_value(w, v.args[0])
        self.op(0xC1, 7, w, imm=b"\x3F")
        self.store(v.loc, w)

    def small_or_wide(self, q: Loc) -> None:
        """Unsigned rax / q, using the much faster 32-bit divide when both fit. Clobbers rdx."""
        self.load(RDX, RAX)
        self.op(0x0B, RDX, q)
        self.op(0xC1, 5, RDX, imm=b"\x20")
        wide = self.jump(0x75)
        self.op(0xF7, 6, q, w=0)
        done = self.jump(0xEB)
        self.land(wide)
        self.op(0x31, RDX, RDX, w=0)
        self.op(0xF7, 6, q)
        self.land(done)

    def do_divrem(self, v: Ins) -> None:
        p, q = v.args
        rm = self.operand(q)
        self.load_value(RAX, p)
        if p.lo >= 0 and q.lo > 0:
            self.small_or_wide(rm)
        else:
            self.raw(b"\x48\x99")  # cqo
            self.op(0xF7, 7, rm)
        self.store(v.loc, RAX)

    def do_rem(self, v: Ins) -> None:
        self.store(v.loc, RDX)

    def do_gcd(self, v: Ins) -> None:
        a, b = v.args
        self.load_value(RAX, a)
        self.load_value(R11, b)
        self.op(0x85, R11, R11)
        done = self.jump(0x74)
        top = len(self.out)
        self.small_or_wide(R11)
        self.load(RAX, R11)
        self.load(R11, RDX)
        self.op(0x85, R11, R11)
        self.loop_to(0x75, top)
        self.land(done)
        self.store(v.loc, RAX)

    def do_ipow(self, v: Ins) -> None:
        base, e = v.args
        self.load_value(RDX, base)
        self.load_value(R11, e)
        self.raw(b"\xB8\x01\0\0\0")  # result = 1
        top = len(self.out)
        self.raw(b"\x41\xF6\xC3\x01")  # test r11b, 1
        even = self.jump(0x74)
        self.op(0x0FAF, RAX, RDX)
        self.bail_if(0)
        self.land(even)
        self.op(0xD1, 5, R11)  # shr r11, 1
        done = self.jump(0x74)
        self.op(0x0FAF, RDX, RDX)
        self.bail_if(0)
        self.loop_to(0xEB, top)
        self.land(done)
        self.store(v.loc, RAX)

    def do_table(self, v: Ins) -> None:
        i = self.at(v.args[0])
        if not isinstance(i, int):
            self.load(RAX, i)
            i = RAX
        self.address(R11, v.imm)
        w = self.target(v, None, RAX)
        self.op(0x8B, w, Mem(R11, 0), index=i)
        self.store(v.loc, w)

    def compare(self, a: Ins, b: Ins) -> None:
        x = self.operand(a)
        if b.op == "int" and -2**31 <= b.imm < 2**31:
            short = -128 <= b.imm < 128
            if b.imm == 0 and isinstance(x, int):
                self.op(0x85, x, x)
            else:
                self.op(0x83 if short else 0x81, 7, x, imm=struct.pack("<b" if short else "<i", b.imm))
            return
        if not isinstance(x, int):
            self.load(R11, x)
            x = R11
        if b.op == "int":
            self.address(RDX, b.imm & 2**64 - 1)
        self.op(0x3B, x, RDX if b.op == "int" else self.at(b))

    def do_guard(self, v: Ins) -> None:
        self.compare(*v.args)
        self.bail_if(CC[FLIP[v.tag]])

    def do_select(self, v: Ins) -> None:
        a, b, x, y = v.args
        self.load_value(RAX, y)
        if b.op == "int" and not -2**31 <= b.imm < 2**31:
            raise Unsupported("select against a big constant")
        self.compare(a, b)
        if x.op == "int":
            n = x.imm & 2**64 - 1
            self.address(RDX, n)  # mov leaves the flags alone
        self.op(0x0F40 | CC[v.tag], RAX, RDX if x.op == "int" else self.at(x))
        self.store(v.loc, RAX)

    def do_small(self, v: Ins) -> None:
        self.address(RAX, EXACT)
        self.op(0x03, RAX, self.at(v.args[0]))
        self.op(0xC1, 5, RAX, imm=b"\x36")  # nonzero unless 0 <= x + 2^53 < 2^54
        self.bail_if(5)

    # ---- doubles ----

    def fbinary(self, v: Ins) -> None:
        a, b = v.args
        if v.op in ("fadd", "fmul") and isinstance(v.loc, int) and self.at(b) == v.loc:
            a, b = b, a
        w = self.target(v, None if a is b else self.at(b), 15)
        self.fload(w, self.at(a))
        self.op(0x0F00 | FBIN[v.op], w, w if a is b else self.at(b), w=0, prefix=b"\xF2")
        self.fstore(v.loc, w)

    do_fadd = do_fsub = do_fmul = do_fdiv = do_fmin = do_fmax = fbinary

    def mask(self, v: Ins, opcode: int, pool: Pool) -> None:
        w = self.target(v, None, 15)
        self.fload(w, self.at(v.args[0]))
        self.op(opcode, w, pool, w=0)
        self.fstore(v.loc, w)

    def do_fabs(self, v: Ins) -> None:
        self.mask(v, 0x0F54, MAGNITUDE)

    def do_fneg(self, v: Ins) -> None:
        self.mask(v, 0x0F57, SIGN)

    def do_copysign(self, v: Ins) -> None:
        size, sign = v.args  # size is a positive constant
        self.fload(15, self.at(sign))
        self.op(0x0F54, 15, SIGN, w=0)
        self.fload(14, self.at(size))
        self.op(0x0F56, 15, 14, w=0)
        self.fstore(v.loc, 15)

    def do_fsqrt(self, v: Ins) -> None:
        w = self.target(v, None, 15)
        self.op(0x0F51, w, self.at(v.args[0]), w=0, prefix=b"\xF2")
        self.fstore(v.loc, w)

    def do_fround(self, v: Ins) -> None:
        w = self.target(v, None, 15)
        self.op(0x0F3A0B, w, self.at(v.args[0]), w=0, prefix=b"\x66", imm=bytes([8 | v.imm]))
        self.fstore(v.loc, w)

    def do_i2f(self, v: Ins) -> None:
        w = self.target(v, None, 15)
        self.op(0x0F57, w, w, w=0)  # breaks a false dependency
        self.op(0x0F2A, w, self.at(v.args[0]), prefix=b"\xF2")
        self.fstore(v.loc, w)

    def do_f2i(self, v: Ins) -> None:
        w = self.target(v, None, RAX)
        self.op(0x0F2C, w, self.at(v.args[0]), prefix=b"\xF2")
        self.store(v.loc, w)

    def do_bits(self, v: Ins) -> None:
        self.fload(15, self.at(v.args[0]))
        self.op(0x0F7E, 15, RAX, prefix=b"\x66")
        self.store(v.loc, RAX)

    def do_fguard(self, v: Ins) -> None:
        a, b = v.args if v.tag == "ge" else v.args[::-1]
        x = self.at(a)
        if not isinstance(x, int):
            self.fload(15, x)
            x = 15
        self.op(0x0F2E, x, self.at(b), w=0, prefix=b"\x66")
        self.bail_if(2 if v.tag == "ge" else 6)  # jb / jbe, both also taken for NaN

    def do_call(self, v: Ins) -> None:
        locs = [self.at(a) for a in v.args]
        if len(locs) == 2 and locs[1] == 0:
            self.fload(15, 0)
            locs[1] = 15
        for reg, src in enumerate(locs):
            self.fload(reg, src)
        self.address(RAX, LIBM[v.tag][1])
        self.raw(b"\xFF\xD0")
        self.fstore(v.loc, 0)


# ---------------------------------------------------------------- running traces

class MethodDef(ctypes.Structure):
    _fields_ = (("name", ctypes.c_char_p), ("function", ctypes.c_void_p), ("flags", ctypes.c_int), ("doc", ctypes.c_char_p))
    keep: tuple[object, ...]


if SUPPORTED:
    MPROTECT = ctypes.CDLL(None, use_errno=True).mprotect
    MPROTECT.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    PY_TO_INT, PY_FROM_INT, PY_FROM_FLOAT = (
        ctypes.cast(getattr(ctypes.pythonapi, name), ctypes.c_void_p).value or 0
        for name in ("PyLong_AsLongLong", "PyLong_FromLongLong", "PyFloat_FromDouble"))
    NEW_BUILTIN = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.POINTER(MethodDef), ctypes.py_object, ctypes.c_void_p)(
        ("PyCFunction_NewEx", ctypes.pythonapi))
METH_FASTCALL = 0x80


class Trace:
    """Executable machine code. Pages are writable first, then executable, never both.

    call(*literals) returns the value, or None after a bail. Literals must be ints in 0..MAX.
    """

    def __init__(self, shape: Node, kinds: str) -> None:
        c = Compiler(shape, kinds)
        if c.slots > 100:
            raise Unsupported("too many literals")
        self.buffer = (ctypes.c_int64 * (2 + c.slots))()
        a = Assembler(c.code, c.slots, ctypes.addressof(self.buffer))
        self.ir, self.machine_code = c.code, bytes(a.out[:a.size])
        pages = mmap.mmap(-1, len(a.out), prot=mmap.PROT_READ | mmap.PROT_WRITE)
        pages.write(a.out)
        address = ctypes.addressof(ctypes.c_char.from_buffer(pages))
        if MPROTECT(address, len(a.out), mmap.PROT_READ | mmap.PROT_EXEC):
            raise OSError(ctypes.get_errno(), "mprotect")
        method = MethodDef(b"trace", address, METH_FASTCALL, None)
        method.keep = pages, self.buffer
        # As its "self", method lives exactly as long as the builtin.
        self.native: Callable[..., int | float | None] = NEW_BUILTIN(method, method, None)
        result = c.code[-1].args
        fraction = len(result) == 2 and result[1].hi != 1
        self.call: Callable[..., int | Fraction | float | None] = self.call_fraction if fraction else self.native

    def call_fraction(self, *literals: int) -> Fraction | None:
        return Fraction(self.buffer[0], self.buffer[1]) if self.native(*literals) else None


class Shape:
    """Everything compiled for one expression shape."""

    def __init__(self) -> None:
        self.traces: dict[str, Trace | None] = {}  # kinds -> Trace, or None if unsupported
        self.calls: list[Callable[..., int | Fraction | float | None]] = []
        self.seen = 0  # times interpreted


cache: OrderedDict[Node, Shape] = OrderedDict()  # shape -> Shape
templates: dict[str, Shape] = {}  # text without its numbers -> Shape
NUMBER = re.compile(r"(?<![a-z0-9.])(0x[0-9a-f]+|0b[01]+|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", re.I | re.A)


def template(text: str) -> tuple[str, list[int]]:
    """(text with its numbers replaced by markers, the numbers as literals)

    Only texts that parsed are ever stored. In those a number is always next to an operator, bracket,
    comma or space, so any other text with the same template has the same tree.
    """
    parts = NUMBER.split(text)
    numbers = parts[1::2]
    try:
        return "\0".join(parts[::2]), [*map(int, numbers)]
    except ValueError:  # decimals, hex or binary
        literals: list[int] = []
        for i, t in enumerate(numbers):
            v = Fraction(int(t, 0) if t[:2].lower() in ("0x", "0b") else t)
            literals.append(v.numerator)
            if v.denominator != 1:
                literals.append(v.denominator)
            parts[2 * i + 1] = "\0" if v.denominator == 1 else "\1"
        return "".join(parts), literals


def quick(text: str) -> int | Fraction | float | None:
    """The value of a text whose template has been compiled, else None."""
    key, literals = template(text)
    known = templates.get(key)
    if known is None or (len(text) > 18 and literals and max(literals) > MAX):
        return None
    for call in known.calls:
        v = call(*literals)
        if v is not None:
            return v
    return None


def shape(tree: Node, literals: list[int]) -> Node:
    """The tree with literals moved out, so that it can be a cache key."""
    if isinstance(tree, Num):
        v = tree.value
        literals.append(v.numerator)
        if v.denominator != 1:
            literals.append(v.denominator)
        return Slot(v.denominator == 1)
    return Op(tree.name, tuple(shape(a, literals) for a in tree.args)) if isinstance(tree, Op) else tree


def run(tree: Node) -> tuple[int | Fraction | float | None, Node | None]:
    """(value or None, shape). None means the interpreter must answer, then learn() may help next time."""
    if not SUPPORTED:
        return None, None
    literals: list[int] = []
    key = shape(tree, literals)
    known = cache.get(key)
    if known is None:
        return None, key
    cache.move_to_end(key)
    if max(literals, default=0) <= MAX:
        for call in known.calls:
            v = call(*literals)
            if v is not None:
                return v, key
    return None, key


def learn(text: str, key: Node, kinds: Sequence[str]) -> None:
    """Compile a hot shape for the kinds that the interpreter just saw, and let quick() find it by text."""
    known = cache.get(key)
    if known is None:
        known = cache[key] = Shape()
    known.seen += 1
    kinds = "".join(kinds)
    if known.seen >= HOT and kinds not in known.traces and len(known.traces) < MAX_TRACES:
        known.traces[kinds] = None
        try:
            t = known.traces[kinds] = Trace(key, kinds)
            known.calls.append(t.call)
        except Unsupported:
            pass
        except Exception:
            log.exception("could not compile %s for %s", key, kinds)
    if len(cache) > MAX_SHAPES:
        cache.popitem(last=False)
    remember(text, key)


def remember(text: str, key: Node | None) -> None:
    if key is not None and key in cache:
        name = template(text)[0]
        templates.pop(name, None)
        templates[name] = cache[key]
        if len(templates) > MAX_TEMPLATES:
            del templates[next(iter(templates))]


def main(text: str) -> None:  # python jit.py '2^3-1' shows the optimized IR and the machine code
    import maths
    tree = maths.Parser(text).parse()
    kinds: list[str] = []
    maths.interpret(tree, kinds)
    t = Trace(shape(tree, []), "".join(kinds))
    names: dict[int, str] = {}

    def show(a: Ins) -> str:
        return (str(a.imm) if a.op == "int" else str(Graph.constant(a)) if a.op == "float" else
                f"arg{a.imm}" if a.op == "param" else names[id(a)])

    for v in t.ir:
        names[id(v)] = f"v{len(names)}"
        left = f"{names[id(v)]} = " if v.type else ""
        print(f"  {left}{v.op}{'!' if v.check else ''} {v.imm if v.op == 'fround' else v.tag} "
              + ", ".join(map(show, v.args)))
    print(f"\n{len(t.machine_code)} bytes: {t.machine_code.hex()}\n")
    with tempfile.NamedTemporaryFile() as f:
        f.write(t.machine_code)
        f.flush()
        try:
            command = ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", "--no-show-raw-insn", f.name]
            print(subprocess.run(command, capture_output=True, text=True, check=False).stdout.split("<.data>:\n")[-1])
        except FileNotFoundError:
            print("Install binutils to see it disassembled.")


if __name__ == "__main__":
    import jit  # the same module that maths uses, not this second copy
    jit.main(sys.argv[1])
