"""Bounded exact arithmetic. A hand-written parser: user text never becomes code directly.

Text is parsed to a tree of (operation, *operands). jit.py compiles the tree to native code.
interpret() is the reference: it runs whatever the native code declines, such as big numbers.
"""
import math, operator, re
from fractions import Fraction

import jit

MAX_BITS = 10_000
TOKEN = re.compile(r"\s*(0x[0-9a-f]+|0b[01]+|[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[a-z][a-z0-9]*|\*\*|//|[-+*/%^!(),])", re.I | re.A)


class MathError(Exception):
    pass


def norm(v):
    """Keep exact values exact, and snap floats that are integers up to rounding error."""
    if isinstance(v, float):
        if not math.isfinite(v):
            raise MathError("result is not finite")
        r = round(v)
        return Fraction(r) if abs(v) < 1e15 and abs(v - r) < 1e-9 else v
    v = Fraction(v)
    if max(v.numerator.bit_length(), v.denominator.bit_length()) > MAX_BITS:
        raise MathError("number is too big")
    return v


def integer(v):
    if isinstance(v, float) or v.denominator != 1:
        raise MathError("needs a whole number")
    return v.numerator


def power(a, b):
    if isinstance(a, Fraction) and isinstance(b, Fraction) and b.denominator == 1:
        if max(a.numerator.bit_length(), a.denominator.bit_length()) * abs(b) > MAX_BITS and abs(a) != 1 and a != 0:
            raise MathError("number is too big")
        return a ** b.numerator
    v = float(a) ** float(b)
    if isinstance(v, complex):
        raise MathError("result is complex")
    return v


def factorial(v):
    n = integer(v)
    if not 0 <= n <= 1000:
        raise MathError("factorial out of range")
    return math.factorial(n)


def sqrt(v):
    if isinstance(v, Fraction) and v >= 0:
        r = Fraction(math.isqrt(v.numerator), math.isqrt(v.denominator))
        if r * r == v:
            return r
    return math.sqrt(v)


def icbrt(n):
    """Floor of the cube root of n >= 0."""
    lo, hi = 0, 1 << (n.bit_length() // 3 + 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if mid ** 3 <= n else (lo, mid - 1)
    return lo


def cbrt(v):
    if isinstance(v, Fraction):
        r = Fraction(icbrt(abs(v.numerator)), icbrt(v.denominator))
        if r ** 3 == abs(v):
            return r if v >= 0 else -r
    return math.cbrt(v)


def log(base):
    def f(v):
        try:
            return math.log(v, base) if base != 2 else math.log2(v)
        except OverflowError:  # too big for a float, but its parts are not too big for log
            return (math.log(v.numerator) - math.log(v.denominator)) / math.log(base)
    return f


def fib(v):
    n = integer(v)
    if not 0 <= n <= 14000:
        raise MathError("fib out of range")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def gamma(v):
    if isinstance(v, Fraction) and v.denominator == 1 and v > 0:
        return factorial(v - 1)
    return math.gamma(v)


def round_half_up(v):
    """Halves round away from zero, unlike Python's round()."""
    n = math.floor(abs(Fraction(v)) + Fraction(1, 2))
    return n if v >= 0 else -n


FUNCS = {name: getattr(math, name) for name in (
    "acos acosh asin asinh atan atanh ceil cos cosh exp expm1 floor lgamma log1p radians "
    "sin sinh tan tanh trunc").split()}
FUNCS |= {f"log{n}": log(n) for n in range(2, 11)}
FUNCS |= {"abs": abs, "cbrt": cbrt, "fact": factorial, "factorial": factorial, "fib": fib, "gamma": gamma,
          "ln": log(math.e), "log": log(10), "round": round_half_up, "sign": lambda v: (v > 0) - (v < 0),
          "sqrt": sqrt}
FUNCS2 = {"atan2": math.atan2, "gcd": lambda a, b: math.gcd(integer(a), integer(b)),
          "hypot": None,  # interpret() spells it out as sqrt(a*a + b*b)
          "lcm": lambda a, b: math.lcm(integer(a), integer(b)), "max": max, "min": min, "pow": power}
CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "phi": (1 + math.sqrt(5)) / 2}


OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
       "//": operator.floordiv, "%": operator.mod, "^": power, **FUNCS, **FUNCS2}
ALIASES = {"**": "^", "pow": "^", "factorial": "fact"}


class Parser:
    def __init__(self, text):
        self.toks, pos, text = [], 0, text.rstrip()
        while pos < len(text):
            m = TOKEN.match(text, pos)
            if not m:
                raise MathError("not an expression")
            self.toks.append(m[1].lower())
            pos = m.end()
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ""

    def next(self):
        t = self.peek()
        self.i += 1
        return t

    def want(self, t):
        if self.next() != t:
            raise MathError(f"expected {t}")

    def parse(self):
        v = self.sum()
        if self.peek():
            raise MathError("not an expression")
        return v

    def sum(self):
        v = self.product()
        while self.peek() in ("+", "-"):
            v = (self.next(), v, self.product())
        return v

    def product(self):
        v = self.unary()
        while self.peek() in ("*", "/", "//", "%"):
            v = (self.next(), v, self.unary())
        return v

    def unary(self):
        if self.peek() in ("+", "-"):
            return self.unary() if self.next() == "+" else ("neg", self.unary())
        v = self.postfix()
        if self.peek() in ("^", "**"):
            self.next()
            v = ("^", v, self.unary())
        return v

    def postfix(self):
        v = self.atom()
        while self.peek() == "!":
            self.next()
            v = ("fact", v)
        return v

    def atom(self):
        t = self.next()
        if t == "(":
            v = self.sum()
            self.want(")")
            return v
        if t[:2] in ("0x", "0b"):
            return ("num", norm(int(t, 0)))
        if t[:1].isdigit() or t[:1] == ".":
            return ("num", norm(Fraction(t)))
        if t in CONSTS:
            return ("const", CONSTS[t])
        if t in FUNCS or t in FUNCS2:
            self.want("(")
            args = [self.sum()]
            if t in FUNCS2:
                self.want(",")
                args.append(self.sum())
            self.want(")")
            return (ALIASES.get(t, t), *args)
        raise MathError("not an expression")


def interpret(node, kinds):
    """Evaluate a tree, appending the kind of each operation's result for the JIT."""
    op, *args = node
    if op in ("num", "const"):
        return args[0]
    args = [interpret(a, kinds) for a in args]

    def step(op, *args):
        v = norm(OPS[op](*args))
        kinds.append(jit.kind(v))
        return v
    if op == "neg":
        return -args[0]
    if op == "hypot":
        a, b = args
        return step("sqrt", step("+", step("*", a, a), step("*", b, b)))
    return step(op, *args)


def evaluate(text, native=True):
    """Return an int, a Fraction that is not whole, or a float that is not near a whole number.

    Raises MathError for anything invalid. native=False is for tests.
    """
    if len(text) > 200:
        raise MathError("expression is too long")
    if text.isascii() and text.isdigit():
        return int(text)
    if native:
        v = jit.quick(text)
        if v is not None:
            return v
    try:
        tree = Parser(text.replace("×", "*").replace("÷", "/").replace("−", "-")).parse()
        v = key = None
        if native and tree[0] not in ("num", "const"):
            v, key = jit.run(tree)
            if v is not None:
                jit.remember(text, key)
                return v
        kinds = []
        v = norm(interpret(tree, kinds))
        if key:
            jit.learn(text, key, kinds)
        return v.numerator if isinstance(v, Fraction) and v.is_integer() else v
    except (ArithmeticError, ValueError, RecursionError, TypeError) as e:
        raise MathError(str(e)[:100] or "cannot evaluate") from e


def as_int(v):
    return v if isinstance(v, int) else None


def show(v):
    return str(v) if isinstance(v, int) else f"{float(v):.12g}"
