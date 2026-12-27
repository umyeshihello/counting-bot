"""Bounded exact arithmetic. A hand-written parser: user text never becomes code directly.

Text is parsed to a tree of (operation, *operands). jit.py compiles the tree to native code.
interpret() is the reference: it runs whatever the native code declines, such as big numbers.
"""
import math
import operator
import re
from collections.abc import Callable
from fractions import Fraction

import jit

type Number = Fraction | float
type Function = Callable[..., Number]

MAX_BITS = 10_000
TOKEN = re.compile(r"\s*(0x[0-9a-f]+|0b[01]+|[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[a-z][a-z0-9]*|\*\*|//|[-+*/%^!(),])", re.I | re.A)


class MathError(Exception):
    pass


def norm(v: Number) -> Number:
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


def integer(v: Number) -> int:
    """What fact, fib, gcd, lcm and % do to their operands, like the original bot."""
    return round_half_up(v)


def power(a: Number, b: Number) -> Number:
    if isinstance(a, Fraction) and isinstance(b, Fraction) and b.denominator == 1:
        if max(a.numerator.bit_length(), a.denominator.bit_length()) * abs(b) > MAX_BITS and abs(a) != 1 and a != 0:
            raise MathError("number is too big")
        exact: Fraction = a ** b.numerator
        return exact
    v: float | complex = float(a) ** float(b)
    if isinstance(v, complex):
        raise MathError("result is complex")
    return v


def factorial(v: Number) -> int:
    n = integer(v)
    if not 0 <= n <= 1000:
        raise MathError("factorial out of range")
    return math.factorial(n)


def sqrt(v: Number) -> Number:
    if isinstance(v, Fraction) and v >= 0:
        r = Fraction(math.isqrt(v.numerator), math.isqrt(v.denominator))
        if r * r == v:
            return r
    return math.sqrt(v)


def icbrt(n: int) -> int:
    """Floor of the cube root of n >= 0."""
    lo, hi = 0, 1 << (n.bit_length() // 3 + 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if mid ** 3 <= n else (lo, mid - 1)
    return lo


def cbrt(v: Number) -> Number:
    if isinstance(v, Fraction):
        r = Fraction(icbrt(abs(v.numerator)), icbrt(v.denominator))
        if r ** 3 == abs(v):
            return r if v >= 0 else -r
    return math.cbrt(v)


def log(base: float) -> Function:
    def f(v: Number) -> float:
        try:
            return math.log(v, base) if base != 2 else math.log2(v)
        except OverflowError:  # too big for a float, but its parts are not too big for log
            v = Fraction(v)
            return (math.log(v.numerator) - math.log(v.denominator)) / math.log(base)
    return f


def fib(v: Number) -> int:
    n = integer(v)
    if abs(n) > 14000:
        raise MathError("fib out of range")
    a, b = 0, 1
    for _ in range(abs(n)):
        a, b = b, a + b
    return -a if n < 0 and n % 2 == 0 else a


def gamma(v: Number) -> Number:
    if isinstance(v, Fraction) and v.denominator == 1 and v > 0:
        return factorial(v - 1)
    return math.gamma(v)


def round_half_up(v: Number) -> int:
    """Halves round away from zero, unlike Python's round()."""
    n = math.floor(abs(Fraction(v)) + Fraction(1, 2))
    return n if v >= 0 else -n


def sign(v: Number) -> int:
    return (v > 0) - (v < 0)


def gcd(a: Number, b: Number) -> int:
    return math.gcd(integer(a), integer(b))


def lcm(a: Number, b: Number) -> int:
    """Negative if exactly one operand is."""
    x, y = integer(a), integer(b)
    return x // math.gcd(x, y) * y if x and y else 0


def mod(a: Number, b: Number) -> int:
    return integer(a) % integer(b)


def hypot(a: Number, b: Number) -> Number:
    return sqrt(norm(norm(a * a) + norm(b * b)))


FUNCS: dict[str, Function] = {name: getattr(math, name) for name in (
    "acos", "acosh", "asin", "asinh", "atan", "atanh", "ceil", "cos", "cosh", "exp", "expm1", "floor", "lgamma", "log1p",
    "radians", "sin", "sinh", "tan", "tanh", "trunc")}
FUNCS |= {f"log{n}": log(n) for n in range(2, 11)}
FUNCS |= {"abs": abs, "cbrt": cbrt, "fact": factorial, "factorial": factorial, "fib": fib, "gamma": gamma,
          "ln": log(math.e), "log": log(math.e), "round": round_half_up, "sign": sign, "sqrt": sqrt}
FUNCS2: dict[str, Function] = {"atan2": math.atan2, "gcd": gcd, "hypot": hypot, "lcm": lcm, "max": max, "min": min, "pow": power}
CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "phi": (1 + math.sqrt(5)) / 2}

OPS: dict[str, Function] = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
                            "//": operator.floordiv, "%": mod, "^": power, **FUNCS, **FUNCS2}
SYMBOLS = str.maketrans({"\N{MULTIPLICATION SIGN}": "*", "\N{DIVISION SIGN}": "/", "\N{MINUS SIGN}": "-"})
ALIASES = {"**": "^", "pow": "^", "factorial": "fact"}


def number(literal: int | str) -> jit.Num:
    v = norm(Fraction(literal))
    return jit.Num(Fraction(v))


class Parser:
    def __init__(self, text: str) -> None:
        self.toks: list[str] = []
        pos, text = 0, text.rstrip()
        while pos < len(text):
            m = TOKEN.match(text, pos)
            if not m:
                raise MathError("not an expression")
            self.toks.append(m[1].lower())
            pos = m.end()
        self.i = 0

    def peek(self) -> str:
        return self.toks[self.i] if self.i < len(self.toks) else ""

    def next(self) -> str:
        t = self.peek()
        self.i += 1
        return t

    def want(self, t: str) -> None:
        if self.next() != t:
            raise MathError(f"expected {t}")

    def parse(self) -> jit.Node:
        v = self.sum()
        if self.peek():
            raise MathError("not an expression")
        return v

    def sum(self) -> jit.Node:
        v = self.product()
        while self.peek() in ("+", "-"):
            v = jit.Op(self.next(), (v, self.product()))
        return v

    def product(self) -> jit.Node:
        v = self.unary()
        while self.peek() in ("*", "/", "//", "%"):
            v = jit.Op(self.next(), (v, self.unary()))
        return v

    def unary(self) -> jit.Node:
        if self.peek() in ("+", "-"):
            return self.unary() if self.next() == "+" else jit.Op("neg", (self.unary(),))
        v = self.postfix()
        if self.peek() in ("^", "**"):
            self.next()
            v = jit.Op("^", (v, self.unary()))
        return v

    def postfix(self) -> jit.Node:
        v = self.atom()
        while self.peek() == "!":
            self.next()
            v = jit.Op("fact", (v,))
        return v

    def atom(self) -> jit.Node:
        t = self.next()
        if t == "(":
            v = self.sum()
            self.want(")")
            return v
        if t[:2] in ("0x", "0b"):
            return number(int(t, 0))
        if t[:1].isdigit() or t[:1] == ".":
            return number(t)
        if t in CONSTS:
            return jit.Const(CONSTS[t])
        if t in FUNCS or t in FUNCS2:
            self.want("(")
            args = [self.sum()]
            if t in FUNCS2:
                self.want(",")
                args.append(self.sum())
            self.want(")")
            return jit.Op(ALIASES.get(t, t), tuple(args))
        raise MathError("not an expression")


def interpret(node: jit.Node, kinds: list[str]) -> Number:
    """Evaluate a tree, appending the kind of each operation's result for the JIT."""
    if isinstance(node, (jit.Num, jit.Const)):
        return node.value
    if isinstance(node, jit.Slot):
        raise TypeError("the literal was moved out")
    args = [interpret(a, kinds) for a in node.args]

    def step(op: str, *args: Number) -> Number:
        v = norm(OPS[op](*args))
        kinds.append(jit.kind(v))
        return v
    if node.name == "neg":
        return -args[0]
    if node.name == "hypot":  # in steps, because the JIT needs to know their kinds too
        a, b = args
        return step("sqrt", step("+", step("*", a, a), step("*", b, b)))
    return step(node.name, *args)


def evaluate(text: str, native: bool = True) -> Number:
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
        tree = Parser(text.translate(SYMBOLS)).parse()
        key = None
        if native and isinstance(tree, jit.Op):
            v, key = jit.run(tree)
            if v is not None:
                jit.remember(text, key)
                return v
        kinds: list[str] = []
        result = norm(interpret(tree, kinds))
        if key is not None:
            jit.learn(text, key, kinds)
        return result.numerator if isinstance(result, Fraction) and result.is_integer() else result
    except (ArithmeticError, ValueError, RecursionError, TypeError) as e:
        raise MathError(str(e)[:100] or "cannot evaluate") from e


def show(v: Number) -> str:
    return str(v) if isinstance(v, int) else f"{float(v):.12g}"
