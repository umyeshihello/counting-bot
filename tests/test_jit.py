"""Native code must agree exactly with the interpreter."""
import gc
import random
import subprocess
import sys
from pathlib import Path

import pytest

import jit
import maths
from maths import MathError

BINARY = ["+", "-", "*", "/", "//", "%", "^"]
F1, F2 = sorted(maths.FUNCS), sorted(maths.FUNCS2)
EDGE = ["0", "1", "2", "0.5", "1.5", "2.5", "3", "7", "20", "21", "22", "90", "92", "93", "100", "0.1", "0.001", "pi", "e",
    "tau", "phi",
        str(2**31), str(2**53), str(2**53 + 1), str(2**62), str(2**63 - 1), str(2**63), str(10**18), "1000000007", "0x10",
        "0.000000000000000001", "123456789.987654321"]


@pytest.fixture(autouse=True)
def no_compiler_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash in the compiler falls back silently in production. Here it is a failure."""
    jit.cache.clear()
    jit.templates.clear()
    monkeypatch.setattr(jit.log, "exception", lambda *a: pytest.fail(str(a)))


def outcome(text: str, native: bool) -> object:
    try:
        v = maths.evaluate(text, native)
        return type(v), v
    except MathError:
        return "error"


def same(text: str) -> None:
    want = outcome(text, False)
    assert outcome(text, True) == want, text  # maybe interpreted
    assert outcome(text, True) == want, text  # maybe compiled
    assert outcome(text, True) == want, text  # native unless unsupported


def native(text: str) -> object:
    """The result of machine code alone, or None."""
    for _ in range(jit.HOT):
        maths.evaluate(text)
    return jit.run(maths.Parser(text).parse())[0]


def tree(rng: random.Random, depth: int) -> str:
    if depth == 0 or rng.random() < .15:
        return rng.choice([rng.choice(EDGE), str(rng.randint(0, 30)), f"{rng.randint(0, 99)}.{rng.randint(0, 99)}"])

    def sub() -> str:
        return tree(rng, depth - 1)

    k = rng.random()
    if k < .5:
        return f"({sub()}{rng.choice(BINARY)}{sub()})"
    if k < .6:
        return f"(-{sub()})"
    if k < .88:
        return f"{rng.choice(F1)}({sub()})"
    return f"{rng.choice(F2)}({sub()},{sub()})"


def test_every_operation_on_edge_values() -> None:
    signed = EDGE + [f"(-{x})" for x in EDGE]
    for f in F1:
        for x in signed:
            same(f"{f}({x})")
    # Grouped by operation, so that shapes stay in the cache.
    for form in [f"{{}}{op}{{}}" for op in BINARY] + [f"{f}({{}},{{}})" for f in F2]:
        for x in signed:
            for y in signed:
                same(form.format(x, y))


@pytest.mark.parametrize(("depth", "count"), [(2, 700), (3, 500), (4, 150)])
def test_random_expressions(depth: int, count: int) -> None:
    rng = random.Random(depth)
    for _ in range(count):
        same(tree(rng, depth)[:200])


def test_every_operation_really_runs_natively() -> None:
    args = {"acosh": "2", "fib": "9", "fact": "5", "factorial": "5", "gamma": "5"}
    for f in F1:
        assert (native(f"{f}({args.get(f, '0.5')})") is None) == (f == "lgamma"), f
    for text in [f"9{op}2" for op in BINARY] + [f"{f}(9,2)" for f in F2] + ["-9+0", "9!", "1/3+0.25", "exp(40)", "sqrt(0.25)",
                 "cbrt(0.125)", "2^-3", "(-7)%3", "7//(-2)", "round(-2.5)", "round(pi*2)", "sign(-pi*2)", "min(pi*2,e*2)"]:
        assert native(text) is not None, text


@pytest.mark.parametrize(("text", "want"), [
    ("0^0", 1), ("0**0", 1), ("pow(0,0)", 1), ("0.0^0", 1), ("(1-1)^(2-2)", 1), ("0^0^0", 0), ("0^(0^0)", 0), ("(0^0)^0", 1),
    ("0^0^0^0", 1), ("phi^2-phi", 1), ("PHI*2-sqrt(5)", 1), ("tau/pi", 2), ("ln(e)", 1), ("floor(pi)", 3), ("floor(e)", 2),
    ("floor(tau)", 6), ("floor(phi)", 1)])
def test_constants_and_zero_powers(text: str, want: int) -> None:
    assert maths.evaluate(text, False) == maths.evaluate(text) == native(text) == want


def test_traces_are_reused_with_other_numbers() -> None:
    """Code compiled for one set of values must still be right, or bail, for every other set."""
    rng = random.Random(9)
    signed = EDGE[:10] + EDGE[16:]

    def pick() -> str:
        return rng.choice([rng.choice(signed), str(rng.randint(0, 40)), str(rng.randint(0, 2**63 - 1)),
                           f"{rng.randint(0, 9)}.{rng.randint(1, 99)}"])

    for form in [f"{{}}{op}{{}}" for op in BINARY] + [f"{f}({{}},{{}})" for f in F2] + [
            "{}*{}-1", "sqrt({}/{})", "cbrt({}/{})", "round({}/{})", "floor(-{}/{})", "ceil({}-{})", "trunc({}-{})",
            "sign({}-{})",
            "abs({}-{})", "({}-{})%(3-7)", "2^({}-{})", "({}-{})^3", "({}-{})//(0-2)", "min({}/7,{}/9)", "ln({}/{})",
            "gcd({}-9,{}-4)"]:
        for _ in range(120):
            same(form.format(pick(), pick()))


def test_register_pressure_and_calls() -> None:
    for n in (5, 9, 14, 20):
        same("+".join(f"sin({i})*(" for i in range(1, n)) + "1" + ")" * (n - 1))
        same("(" * (n - 1) + "1" + "".join(f"+cos({i}))" for i in range(1, n)))
        same("+(".join(f"{i}*{i + 1}" for i in range(1, n)) + ")" * (n - 2))
        same("+(".join(f"{i}/7" for i in range(1, n)) + ")" * (n - 2))
        same("*(".join(f"({i}.5+pi)" for i in range(1, n)) + ")" * (n - 2))
        same("-(".join(f"({i}+3)*atan2({i},2)" for i in range(1, min(n, 11))) + ")" * (min(n, 11) - 2))


def test_overflow_goes_to_the_interpreter() -> None:
    assert native("9223372036854775806+1") == 2**63 - 1
    assert jit.run(maths.Parser("9223372036854775807+1").parse())[0] is None
    assert maths.evaluate("9223372036854775807+1") == 2**63


def test_same_shape_is_compiled_once(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[jit.Trace] = []
    real = jit.Trace

    def build(shape: jit.Node, kinds: str) -> jit.Trace:
        built.append(real(shape, kinds))
        return built[-1]
    monkeypatch.setattr(jit, "Trace", build)
    for i in range(1, 50):
        assert maths.evaluate(f"{i}*3+{i}") == i * 4
        assert len(built) == (i >= jit.HOT)
    maths.evaluate("123")
    assert len(built) == 1


def test_repeated_shapes_skip_the_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(jit.HOT):
        maths.evaluate("fib(3) + 0x11*2.5")
    monkeypatch.setattr(maths, "Parser", lambda text: pytest.fail("parsed again"))
    assert maths.evaluate("fib(4) + 0b1*3.5") == 6.5
    assert maths.evaluate("fib(10) + 7*0.5") == 58.5


def test_lookalike_texts_do_not_share_code() -> None:
    """Texts that resemble a compiled one but mean something else, or nothing."""
    for good in ("3+4", "log2(8)+1", "0x1+2", "1.5+2", "2*pi", "10-3"):
        same(good)
    for text in ("\0+3", "\0+\0", "\1+2", "3+4 5", "3 5+4", "3+4.", "3.+4", "3+0x", "3+0xg", "3+0b12", "0b1+0b2", "3e5+2",
    "03+04",
                 "log3(8)+1", "log 2(8)+1", "log22(8)+1", "2*pi2", "2*3pi", "LOG2(8)+1", "3+4\n", "\u0663+4", "1_0+2", "3..5+2",
                 "3+99999999999999999999", "9223372036854775807+0", "9223372036854775808+0", "0.00000000000000000000001+2",
                 "0X1F+2", "1.0+2", "1.50+2", "10 - 3", "10\u22123", "-3+4", "+3+4"):
        same(text)


def test_freed_code_is_safe() -> None:
    for n in range(2, 60):
        for _ in range(jit.HOT):
            assert maths.evaluate("+".join("1" * n)) == n
        trace = next(iter(jit.cache.popitem()[1].traces.values()))
        assert trace
        kept = trace.native
        del trace
        jit.templates.clear()
        gc.collect()
        assert kept(*[2] * n) == 2 * n and kept(1) is None and kept() is None


def test_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jit, "MAX_SHAPES", 3)
    for n in range(2, 12):
        assert maths.evaluate("+".join("1" * n)) == n
    assert len(jit.cache) == 3
    for a in ("4", "5", ".5", "1.5", "2", ".25"):
        for b in ("4", "2.5", "0", "9999", ".5"):
            maths.evaluate(f"sqrt({a}+0)^sqrt({b}+0)")
    assert all(len(t.traces) <= jit.MAX_TRACES for t in jit.cache.values())


def test_compiler_failure_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jit.log, "exception", lambda *a: None)
    monkeypatch.setattr(jit, "Trace", lambda *a: 1 / 0)
    assert [maths.evaluate("3+4") for _ in range(4)] == [7] * 4


def test_optimizer() -> None:
    def ir(text: str) -> tuple[list[str], jit.Trace]:
        native(text)
        (trace,) = jit.cache[jit.shape(maths.Parser(text).parse(), [])].traces.values()
        assert trace
        return [v.op for v in trace.ir], trace
    assert ir("floor(pi)+fact(3-3)*0")[0].count("call") == 0
    assert ir("sin(tau/e)^phi")[0] == ["ret"]  # only constants: folded completely
    assert ir("(1+2)*1")[0].count("add") == 1
    assert ir("hypot(sin(3),sin(3))")[0].count("call") == 2  # parameters may differ
    assert ir("hypot(sin(3),1)")[0].count("call") == 1
    assert ir("abs(abs(5))")[0] == ["ret"]  # literals are known to be positive
    _, trace = ir("fib(5)-fib(6)")
    assert not any(v.check for v in trace.ir)  # table values cannot overflow here


def test_code_pages_are_never_writable() -> None:
    native("3+4")
    assert not [line for line in Path("/proc/self/maps").read_text().splitlines() if "rwx" in line]


def test_command_line_shows_the_code() -> None:
    out = subprocess.run([sys.executable, "jit.py", "3+4*2"], capture_output=True, text=True, check=True,
                         cwd=Path(jit.__file__).parent).stdout
    assert "v0 = mul!" in out and "bytes:" in out


def test_log_is_natural_like_the_original_bot() -> None:
    text = "log(exp(sqrt(4)))/(66%5)+(tan(atan2(7,2))+exp(lgamma(5))*(4*(-7/480)))"
    for _ in range(jit.HOT + 1):
        assert abs(maths.evaluate(text) - 4.1) < 1e-9 and abs(maths.evaluate(text, False) - 4.1) < 1e-9
    assert native("log(e^2)") == 2


@pytest.mark.parametrize(("text", "want"), [
    ("-2^2", -4), ("2^3^2", 512), ("0^0^0", 0), ("-7%3", 2), ("7%-3", -2), ("5.5%2", 0), ("round(2.5)", 3), ("round(-2.5)", -3),
    ("trunc(-2.7)", -2), ("fib(0)", 0), ("fib(1)", 1), ("fib(2.5)", 2), ("fib(-6)", -8), ("fact(2.5)", 6), ("gcd(-12,18)", 6),
    ("gcd(1.5,2)", 2), ("lcm(-4,6)", -12)])
def test_parity_with_the_original_bot(text: str, want: int) -> None:
    """Results observed from the original counting bot."""
    for _ in range(jit.HOT + 1):
        assert maths.evaluate(text) == maths.evaluate(text, False) == want


def test_whole_number_operations_round_natively() -> None:
    for text, want in (("5.5%2", 0), ("pi%2", 1), ("fact(e)", 6), ("gcd(5.5,pi*3)", 3), ("lcm(-4,5.5)", -12), ("fib(9.5)", 55)):
        assert native(text) == want, text
    for text in ("fib(-6)", "fib(-5)", "gamma(4.5)", "gamma(pi)", "lcm(0,5)", "lcm(-4,-6)", "(-5.5)%2", "5%(-2.5)", "gamma(8/2)"):
        same(text)
