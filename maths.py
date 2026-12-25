"""Bounded exact arithmetic. A hand-written parser: nothing here evaluates code."""
import math, re
from fractions import Fraction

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


FUNCS = {"sqrt": sqrt, "abs": abs, "floor": math.floor, "ceil": math.ceil, "round": round,
         "factorial": factorial, "sin": math.sin, "cos": math.cos, "tan": math.tan,
         "ln": math.log, "log": math.log10, "log2": math.log2, "exp": math.exp}
FUNCS2 = {"gcd": lambda a, b: math.gcd(integer(a), integer(b)), "min": min, "max": max, "pow": power}
CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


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

    def sum(self):
        v = self.product()
        while self.peek() in ("+", "-"):
            v = norm(v + self.product() if self.next() == "+" else v - self.product())
        return v

    def product(self):
        v = self.unary()
        while self.peek() in ("*", "/", "//", "%"):
            op, r = self.next(), self.unary()
            v = norm(v * r if op == "*" else v / r if op == "/" else v // r if op == "//" else v % r)
        return v

    def unary(self):
        if self.peek() in ("+", "-"):
            return self.unary() if self.next() == "+" else -self.unary()
        v = self.postfix()
        if self.peek() in ("^", "**"):
            self.next()
            v = norm(power(v, self.unary()))
        return v

    def postfix(self):
        v = self.atom()
        while self.peek() == "!":
            self.next()
            v = norm(factorial(v))
        return v

    def atom(self):
        t = self.next()
        if t == "(":
            v = self.sum()
            self.want(")")
            return v
        if t[:2] in ("0x", "0b"):
            return norm(int(t, 0))
        if t[:1].isdigit() or t[:1] == ".":
            return norm(Fraction(t))
        if t in CONSTS:
            return CONSTS[t]
        if t in FUNCS or t in FUNCS2:
            self.want("(")
            args = [self.sum()]
            if t in FUNCS2:
                self.want(",")
                args.append(self.sum())
            self.want(")")
            return norm((FUNCS.get(t) or FUNCS2[t])(*args))
        raise MathError("not an expression")


def evaluate(text):
    """Return a Fraction or float; raise MathError for anything invalid."""
    if len(text) > 200:
        raise MathError("expression is too long")
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        p = Parser(text)
        v = p.sum()
        if p.peek():
            raise MathError("not an expression")
        return norm(v)
    except (ArithmeticError, ValueError, RecursionError, TypeError) as e:
        raise MathError(str(e)[:100] or "cannot evaluate") from e


def as_int(v):
    return v.numerator if isinstance(v, Fraction) and v.denominator == 1 else None


def show(v):
    n = as_int(v)
    return str(n) if n is not None else f"{float(v):.12g}"
