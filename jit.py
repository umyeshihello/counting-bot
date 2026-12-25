"""Compile expression trees to optimized native code with LLVM.

A value is a triple (n, d, f): the exact fraction n/d, or the double f when d is 0. Exact values
are 64-bit and every operation is overflow-checked. Whenever native code could differ from
maths.interpret() (overflow, domain error, unsupported case) it "bails": run() returns None and
the interpreter decides. Literals are parameters, so 3+4 and 8+9 share one compiled function.

Compiling takes 25 ms to 1.5 s, so it happens on a background thread. Until a shape is ready the
interpreter answers, and the bot never waits for LLVM.
"""
import ctypes, logging, math, sys, threading
from collections import OrderedDict, namedtuple
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import llvmlite.binding as llvm
from llvmlite import ir

MAX_NODES = 40  # bounds compile time; larger trees are interpreted
MAX_CACHED = 64  # about 1 MB each
MAX_PENDING = 4
MAX_COMPILES = 500  # per process: llvmlite's pass builder leaks up to 0.2 MB each time
INT_MAX = 2**63 - 1
EXACT_DOUBLE = 2**53

I1, I32, I64, F64 = ir.IntType(1), ir.IntType(32), ir.IntType(64), ir.DoubleType()
llvm.initialize_native_target()
llvm.initialize_native_asmprinter()
TARGET = llvm.Target.from_default_triple()

# The libm that Python's math module uses. The private names stop LLVM from recognising the
# functions and replacing them with variants that round differently.
LIBM = ctypes.CDLL("libm.so.6")
UNARY = ("acos acosh asin asinh atan atanh cbrt cos cosh exp expm1 log log1p log2 sin sinh tan tanh").split()
for _name in (*UNARY, "pow", "atan2"):
    llvm.add_symbol(f"cb_{_name}", ctypes.cast(getattr(LIBM, _name), ctypes.c_void_p).value)

# exact: True or False when known at compile time, None when only known at run time
Value = namedtuple("Value", "n d f exact")


def i64(n):
    return ir.Constant(I64, n)


def f64(x):
    return ir.Constant(F64, x)


def is_one(v):
    return isinstance(v, ir.Constant) and v.constant == 1


def machine():
    return TARGET.create_target_machine(cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten(),
                                        opt=3, jit=True)


class Compiler:
    def __init__(self, tree):
        self.m = ir.Module("expr")
        self.m.triple = llvm.get_process_triple()
        self.gcd_fn, self.pow_fn = self.make_gcd(), self.make_ipow()
        p64 = I64.as_pointer()
        fn = ir.Function(self.m, ir.FunctionType(I32, [p64, p64, F64.as_pointer()]), "expr")
        self.args, out, fout = fn.args
        self.used = 0
        self.b = ir.IRBuilder(fn.append_basic_block("entry"))
        self.bail = fn.append_basic_block("bail")
        ir.IRBuilder(self.bail).ret(ir.Constant(I32, 0))
        v = self.node(tree)
        self.b.store(v.n, out)
        self.b.store(v.d, self.b.gep(out, [i64(1)]))
        self.b.store(v.f, fout)
        self.b.ret(ir.Constant(I32, 1))

    # ---- helper functions in the generated module ----

    def make_gcd(self):
        fn = ir.Function(self.m, ir.FunctionType(I64, [I64, I64]), "gcd")
        fn.linkage = "internal"
        entry, loop, body, done = (fn.append_basic_block(x) for x in ("entry", "loop", "body", "done"))
        ir.IRBuilder(entry).branch(loop)
        b = ir.IRBuilder(loop)
        x, y = b.phi(I64), b.phi(I64)
        b.cbranch(b.icmp_unsigned("==", y, i64(0)), done, body)
        b = ir.IRBuilder(body)
        r = b.urem(x, y)
        b.branch(loop)
        for phi, first, then in ((x, fn.args[0], y), (y, fn.args[1], r)):
            phi.add_incoming(first, entry)
            phi.add_incoming(then, body)
        ir.IRBuilder(done).ret(x)
        return fn

    def make_ipow(self):
        """{result, ok} for base ** e with e >= 0, by repeated squaring."""
        ret = ir.LiteralStructType([I64, I1])
        fn = ir.Function(self.m, ir.FunctionType(ret, [I64, I64]), "ipow")
        fn.linkage = "internal"
        entry, loop, body, square, back, done, fail = (
            fn.append_basic_block(x) for x in ("entry", "loop", "body", "square", "back", "done", "fail"))
        ir.IRBuilder(entry).branch(loop)
        b = ir.IRBuilder(loop)
        acc, base, e = b.phi(I64), b.phi(I64), b.phi(I64)
        b.cbranch(b.icmp_unsigned("==", e, i64(0)), done, body)
        b = ir.IRBuilder(body)
        odd = b.trunc(e, I1)
        mul = b.smul_with_overflow(acc, b.select(odd, base, i64(1)))
        acc2, rest = b.extract_value(mul, 0), b.lshr(e, i64(1))
        more = b.icmp_unsigned("!=", rest, i64(0))
        b.cbranch(b.extract_value(mul, 1), fail, square)
        b = ir.IRBuilder(square)
        sq = b.smul_with_overflow(base, base)
        base2 = b.extract_value(sq, 0)
        # Overflow in the final, unused squaring does not matter.
        b.cbranch(b.and_(more, b.extract_value(sq, 1)), fail, back)
        ir.IRBuilder(back).branch(loop)
        for phi, first, then in ((acc, i64(1), acc2), (base, fn.args[0], base2), (e, fn.args[1], rest)):
            phi.add_incoming(first, entry)
            phi.add_incoming(then, back)
        b = ir.IRBuilder(done)
        b.ret(b.insert_value(ir.Constant(ret, [i64(0), ir.Constant(I1, 1)]), acc, 0))
        ir.IRBuilder(fail).ret(ir.Constant(ret, [i64(0), ir.Constant(I1, 0)]))
        return fn

    # ---- building blocks ----

    def guard(self, ok):
        """Bail unless ok."""
        cont = self.b.append_basic_block("ok")
        self.b.cbranch(ok, cont, self.bail)
        self.b.position_at_end(cont)

    def checked(self, op, x, y):
        r = getattr(self.b, f"{op}_with_overflow")(x, y)
        self.guard(self.b.not_(self.b.extract_value(r, 1)))
        return self.b.extract_value(r, 0)

    def add(self, x, y):
        return self.checked("sadd", x, y)

    def sub(self, x, y):
        return self.checked("ssub", x, y)

    def mul(self, x, y):
        return x if is_one(y) else y if is_one(x) else self.checked("smul", x, y)

    def neg(self, x):
        return self.sub(i64(0), x)

    def iabs(self, x):
        return self.b.select(self.b.icmp_signed("<", x, i64(0)), self.neg(x), x)

    def call(self, name, *args):
        fn = self.m.globals.get(f"cb_{name}") or ir.Function(self.m, ir.FunctionType(F64, [F64] * len(args)), f"cb_{name}")
        return self.b.call(fn, args)

    def intrinsic(self, name, x):
        return self.b.call(self.m.declare_intrinsic(f"llvm.{name}", [F64]), [x])

    def integer(self, n):
        return Value(n, i64(1), f64(0.0), True)

    def fraction(self, n, d):
        """Lowest terms. d must be positive."""
        if is_one(d):
            return self.integer(n)
        g = self.b.call(self.gcd_fn, [self.iabs(n), d])
        return Value(self.b.sdiv(n, g), self.b.sdiv(d, g), f64(0.0), True)

    def snap(self, f):
        """norm() for doubles: finite only, and near-integers become exact."""
        b = self.b
        size = self.intrinsic("fabs", f)
        self.guard(b.fcmp_ordered("<", size, f64(math.inf)))
        r = self.intrinsic("roundeven", f)
        near = b.and_(b.fcmp_ordered("<", size, f64(1e15)),
                      b.fcmp_ordered("<", self.intrinsic("fabs", b.fsub(f, r)), f64(1e-9)))
        return Value(b.fptosi(b.select(near, r, f64(0.0)), I64), b.zext(near, I64), f, None)

    def small(self, n):
        """Bail unless the double nearest n is n itself."""
        self.guard(self.b.icmp_unsigned("<=", self.b.add(n, i64(EXACT_DOUBLE)), i64(2 * EXACT_DOUBLE)))

    def exact_to_double(self, v):
        self.small(v.n)
        n = self.b.sitofp(v.n, F64)
        if is_one(v.d):
            return n
        self.small(v.d)
        return self.b.fdiv(n, self.b.sitofp(v.d, F64))

    def is_exact(self, v):
        return ir.Constant(I1, int(v.exact)) if v.exact is not None else self.b.icmp_unsigned("!=", v.d, i64(0))

    def either(self, cond, known, yes, no):
        """Branch on cond, or emit one side when the answer is known at compile time."""
        if known is not None:
            return yes() if known else no()
        b, ends = self.b, []
        blocks = [b.append_basic_block(x) for x in ("yes", "no")]
        join = b.append_basic_block("join")
        b.cbranch(cond, *blocks)
        for block, emit in zip(blocks, (yes, no)):
            b.position_at_end(block)
            v = emit()
            ends.append((v, b.block))
            b.branch(join)
        b.position_at_end(join)
        if not isinstance(ends[0][0], Value):
            phi = b.phi(F64)
            for v, block in ends:
                phi.add_incoming(v, block)
            return phi
        phis = [b.phi(t) for t in (I64, I64, F64)]
        for v, block in ends:
            for phi, x in zip(phis, v):
                phi.add_incoming(x, block)
        kinds = {v.exact for v, _ in ends}
        return Value(*phis, kinds.pop() if len(kinds) == 1 else None)

    def double(self, v):
        return self.either(self.is_exact(v), v.exact, lambda: self.exact_to_double(v), lambda: v.f)

    def by_kind(self, args, exact, inexact):
        """exact(*args) when every operand is exact, otherwise inexact(*doubles)."""
        kinds = [a.exact for a in args]
        known = False if False in kinds else True if all(kinds) else None
        cond = self.is_exact(args[0])
        for a in args[1:]:
            cond = self.b.and_(cond, self.is_exact(a))
        return self.either(cond, known, lambda: exact(*(a._replace(exact=True) for a in args)),
                           lambda: inexact(*(self.double(a) for a in args)))

    def unsupported(self, *_):
        self.guard(ir.Constant(I1, 0))
        return self.integer(i64(0))

    def need_int(self, v):
        self.guard(self.is_exact(v))
        self.guard(self.b.icmp_signed("==", v.d, i64(1)))
        return v.n

    def floor_div(self, p, q):
        """Floor of p/q for q > 0."""
        b = self.b
        t = b.sdiv(p, q)
        return b.sub(t, b.zext(b.icmp_signed("<", b.srem(p, q), i64(0)), I64))

    # ---- operations ----

    def node(self, tree):
        op, *args = tree
        if op == "num":
            slot, self.used = self.used, self.used + 2
            load = lambda i: self.b.load(self.b.gep(self.args, [i64(i)]))
            whole = args[0] == 1  # see shape(): the denominator, or 0 for "some fraction"
            return Value(load(slot), i64(1) if whole else load(slot + 1), f64(0.0), True)
        if op == "const":
            return Value(i64(0), i64(0), f64(args[0]), False)
        args = [self.node(a) for a in args]
        name = {"+": "plus", "-": "minus", "*": "times", "/": "over", "//": "floordiv", "%": "mod", "^": "power"}.get(op, op)
        if hasattr(self, f"op_{name}"):
            return getattr(self, f"op_{name}")(*args)
        if op in UNARY:
            return self.snap(self.call(op, self.double(args[0])))
        return self.unsupported()

    def op_neg(self, a):
        return self.by_kind([a], lambda a: a._replace(n=self.neg(a.n)),
                            lambda x: Value(i64(0), i64(0), self.b.fneg(x), False))

    def linear(self, op, fop, a, b):
        return self.by_kind([a, b], lambda a, b: self.fraction(
            op(self.mul(a.n, b.d), self.mul(b.n, a.d)), self.mul(a.d, b.d)), lambda x, y: self.snap(fop(x, y)))

    def op_plus(self, a, b):
        return self.linear(self.add, self.b.fadd, a, b)

    def op_minus(self, a, b):
        return self.linear(self.sub, self.b.fsub, a, b)

    def op_times(self, a, b):
        return self.by_kind([a, b], lambda a, b: self.fraction(self.mul(a.n, b.n), self.mul(a.d, b.d)),
                            lambda x, y: self.snap(self.b.fmul(x, y)))

    def ratio(self, a, b):
        """a/b as p/q with q > 0, not reduced."""
        self.guard(self.b.icmp_signed("!=", b.n, i64(0)))
        p, q = self.mul(a.n, b.d), self.mul(b.n, a.d)
        flip = self.b.icmp_signed("<", q, i64(0))
        return self.b.select(flip, self.neg(p), p), self.iabs(q)

    def op_over(self, a, b):
        return self.by_kind([a, b], lambda a, b: self.fraction(*self.ratio(a, b)), lambda x, y: self.snap(self.b.fdiv(x, y)))

    def op_floordiv(self, a, b):
        return self.by_kind([a, b], lambda a, b: self.integer(self.floor_div(*self.ratio(a, b))), self.unsupported)

    def op_mod(self, a, b):
        def exact(a, b):
            whole = self.floor_div(*self.ratio(a, b))
            rest = self.sub(self.mul(a.n, b.d), self.mul(self.mul(b.n, a.d), whole))
            return self.fraction(rest, self.mul(a.d, b.d))
        return self.by_kind([a, b], exact, self.unsupported)

    def ipow(self, x, e):
        if is_one(x):
            return x
        r = self.b.call(self.pow_fn, [x, e])
        self.guard(self.b.extract_value(r, 1))
        return self.b.extract_value(r, 0)

    def op_power(self, a, e):
        def exact(a, e):
            count = self.iabs(e.n)
            n, d = self.ipow(a.n, count), self.ipow(a.d, count)
            down = self.b.icmp_signed("<", e.n, i64(0))
            self.guard(self.b.or_(self.b.not_(down), self.b.icmp_signed("!=", n, i64(0))))
            sign = self.b.select(self.b.icmp_signed("<", n, i64(0)), self.neg(d), d)
            return Value(self.b.select(down, sign, n), self.b.select(down, self.iabs(n), d), f64(0.0), True)
        both = self.b.and_(self.is_exact(a), self.b.and_(self.is_exact(e), self.b.icmp_signed("==", e.d, i64(1))))
        known = False if False in (a.exact, e.exact) else True if a.exact and e.exact and is_one(e.d) else None
        return self.either(both, known, lambda: exact(a, e),
                           lambda: self.snap(self.call("pow", self.double(a), self.double(e))))

    def root(self, v, name, degree):
        """Square or cube root: exact for perfect powers."""
        def exact(v):
            b = self.b
            self.small(v.n)
            self.small(v.d)
            near = self.snap(self.root_of(name, self.exact_to_double(v)))
            perfect, parts = ir.Constant(I1, 1), []
            for x in (v.n, v.d):
                r = b.fptosi(self.intrinsic("roundeven", self.root_of(name, b.sitofp(x, F64))), I64)
                p = b.mul(r, r) if degree == 2 else b.mul(r, b.mul(r, r))
                perfect = b.and_(perfect, b.icmp_signed("==", p, x))
                parts.append(r)
            return Value(b.select(perfect, parts[0], near.n), b.select(perfect, parts[1], near.d), near.f, None)
        return self.by_kind([v], exact, lambda x: self.snap(self.root_of(name, x)))

    def root_of(self, name, x):
        if name == "cbrt":
            return self.call("cbrt", x)
        self.guard(self.b.fcmp_ordered(">=", x, f64(0.0)))
        return self.intrinsic("sqrt", x)

    def op_sqrt(self, v):
        return self.root(v, "sqrt", 2)

    def op_cbrt(self, v):
        return self.root(v, "cbrt", 3)

    def op_hypot(self, a, b):
        return self.op_sqrt(self.op_plus(self.op_times(a, a), self.op_times(b, b)))

    def op_atan2(self, a, b):
        return self.snap(self.call("atan2", self.double(a), self.double(b)))

    def op_radians(self, v):
        return self.snap(self.b.fmul(self.double(v), f64(math.pi / 180)))

    def log(self, v, base):
        x = self.call("log", self.double(v))
        return self.snap(self.b.fdiv(x, f64(math.log(base))))

    def op_ln(self, v):
        return self.log(v, math.e)

    def op_log(self, v):
        return self.log(v, 10)

    def table(self, name, values, index):
        g = self.m.globals.get(name)
        if g is None:
            kind = ir.ArrayType(I64, len(values))
            g = ir.GlobalVariable(self.m, kind, name)
            g.linkage, g.global_constant, g.initializer = "internal", True, ir.Constant(kind, values)
        self.guard(self.b.icmp_unsigned("<", index, i64(len(values))))
        return self.integer(self.b.load(self.b.gep(g, [i64(0), index])))

    def op_fact(self, v):
        return self.table("factorials", FACTORIALS, self.need_int(v))

    def op_gamma(self, v):
        return self.table("factorials", FACTORIALS, self.b.sub(self.need_int(v), i64(1)))

    def op_fib(self, v):
        return self.table("fibs", FIBS, self.need_int(v))

    def op_gcd(self, a, b):
        return self.integer(self.b.call(self.gcd_fn, [self.iabs(self.need_int(a)), self.iabs(self.need_int(b))]))

    def op_lcm(self, a, b):
        x, y = self.iabs(self.need_int(a)), self.iabs(self.need_int(b))
        g = self.b.call(self.gcd_fn, [x, y])
        self.guard(self.b.icmp_signed("!=", g, i64(0)))
        return self.integer(self.mul(self.b.sdiv(x, g), y))

    def op_abs(self, v):
        return self.by_kind([v], lambda v: v._replace(n=self.iabs(v.n)), lambda x: self.snap(self.intrinsic("fabs", x)))

    def op_sign(self, v):
        b = self.b
        diff = lambda up, down: self.integer(b.sub(b.zext(up, I64), b.zext(down, I64)))
        return self.by_kind([v], lambda v: diff(b.icmp_signed(">", v.n, i64(0)), b.icmp_signed("<", v.n, i64(0))),
                            lambda x: diff(b.fcmp_ordered(">", x, f64(0.0)), b.fcmp_ordered("<", x, f64(0.0))))

    def rounding(self, v, exact, name):
        def inexact(x):
            r = self.intrinsic(name, x)
            self.guard(self.b.fcmp_ordered("<", self.intrinsic("fabs", r), f64(float(EXACT_DOUBLE))))
            return self.integer(self.b.fptosi(r, I64))
        return self.by_kind([v], lambda v: v if is_one(v.d) else self.integer(exact(v)), inexact)

    def op_floor(self, v):
        return self.rounding(v, lambda v: self.floor_div(v.n, v.d), "floor")

    def op_ceil(self, v):
        return self.rounding(v, lambda v: self.neg(self.floor_div(self.neg(v.n), v.d)), "ceil")

    def op_trunc(self, v):
        return self.rounding(v, lambda v: self.b.sdiv(v.n, v.d), "trunc")

    def op_round(self, v):
        def exact(v):
            two = i64(2)
            r = self.b.sdiv(self.add(self.mul(self.iabs(v.n), two), v.d), self.mul(v.d, two))
            return self.b.select(self.b.icmp_signed("<", v.n, i64(0)), self.neg(r), r)
        return self.rounding(v, exact, "round")

    def pick(self, a, b, sign):
        """min or max. A mix of exact and inexact operands is left to the interpreter."""
        bld = self.b

        def inexact(x, y):
            for v in (a, b):
                self.guard(bld.not_(self.is_exact(v)))
            return self.snap(bld.select(bld.fcmp_ordered(sign, y, x), y, x))

        def exact(a, b):
            second = bld.icmp_signed(sign, self.mul(b.n, a.d), self.mul(a.n, b.d))
            return Value(bld.select(second, b.n, a.n), bld.select(second, b.d, a.d), f64(0.0), True)
        return self.by_kind([a, b], exact, inexact)

    def op_min(self, a, b):
        return self.pick(a, b, "<")

    def op_max(self, a, b):
        return self.pick(a, b, ">")


for _n in range(3, 11):  # log2 has its own libm function
    setattr(Compiler, f"op_log{_n}", lambda self, v, base=_n: self.log(v, base))

FACTORIALS = [math.factorial(n) for n in range(21)]
FIBS = [0, 1]
while FIBS[-1] + FIBS[-2] <= INT_MAX:
    FIBS.append(FIBS[-1] + FIBS[-2])


def shape(tree, literals):
    """The tree with literals moved out, so that it can be a cache key."""
    op, *args = tree
    if op == "num":
        v = args[0]
        literals += (v.numerator, v.denominator)
        return "num", int(v.denominator == 1)
    return tree if op == "const" else (op, *(shape(a, literals) for a in args))


def size(tree):
    return 1 + sum(size(a) for a in tree[1:] if isinstance(a, tuple))


def optimized(tree):
    """(LLVM module, target machine) for a shape."""
    mod = llvm.parse_assembly(str(Compiler(tree).m))
    mod.verify()
    tm = machine()
    passes = llvm.create_pass_builder(tm, llvm.create_pipeline_tuning_options(speed_level=3))
    passes.getModulePassManager().run(mod, passes)
    return mod, tm


cache = OrderedDict()  # shape -> (function, engine), or None if it failed to compile
pending = set()
compiles = 0
lock = threading.Lock()  # guards cache and pending
worker = ThreadPoolExecutor(1, "jit")


def compile_shape(key):
    try:
        entry = build(key)
    except Exception:
        logging.getLogger("counting.jit").exception("could not compile %s", key)
        entry = None
    evicted = None
    with lock:
        cache[key] = entry
        pending.discard(key)
        if len(cache) > MAX_CACHED:
            evicted = cache.popitem(last=False)
    del evicted  # frees the machine code, outside the lock
    return entry


def lookup(key, wait):
    global compiles
    with lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        if not wait:
            if key not in pending and len(pending) < MAX_PENDING and compiles < MAX_COMPILES:
                pending.add(key)
                compiles += 1
                worker.submit(compile_shape, key)
            return None
    return compile_shape(key)


def build(tree):
    mod, tm = optimized(tree)
    engine = llvm.create_mcjit_compiler(mod, tm)
    engine.finalize_object()
    p64 = ctypes.POINTER(ctypes.c_int64)
    fn = ctypes.PYFUNCTYPE(ctypes.c_int, p64, p64, ctypes.POINTER(ctypes.c_double))(engine.get_function_address("expr"))
    return fn, engine  # the engine owns the machine code


def run(tree, wait=False):
    """The value as a Fraction or float, or None if the interpreter must decide.

    wait=True compiles a new shape right away instead of in the background.
    """
    if size(tree) > MAX_NODES:
        return None
    literals = []
    key = shape(tree, literals)
    if max(literals, default=0) > INT_MAX:
        return None
    entry = lookup(key, wait)
    if entry is None:
        return None
    fn, _engine = entry
    out, f = (ctypes.c_int64 * 2)(), ctypes.c_double()
    if not fn((ctypes.c_int64 * max(1, len(literals)))(*literals), out, f):
        return None
    return Fraction(out[0], out[1]) if out[1] else f.value


if __name__ == "__main__":  # python jit.py '2^3-1' prints the machine code
    import maths
    _mod, _tm = optimized(shape(maths.Parser(sys.argv[1]).parse(), []))
    print(_tm.emit_assembly(_mod))
