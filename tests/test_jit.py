"""Native code must agree exactly with the interpreter."""
import random, time

import jit, maths, pytest
from maths import MathError

BINARY = ["+", "-", "*", "/", "//", "%", "^"]
F1, F2 = sorted(maths.FUNCS), sorted(maths.FUNCS2)
EDGE = ["0", "1", "2", "0.5", "1.5", "2.5", "3", "7", "20", "21", "22", "90", "92", "93", "100", "0.1", "0.001", "pi", "e", "tau", "phi",
        str(2**31), str(2**53), str(2**53 + 1), str(2**62), str(2**63 - 1), str(2**63), str(10**18), "1000000007", "0x10",
        "0.000000000000000001", "123456789.987654321"]


def outcome(text, native):
    try:
        v = maths.evaluate(text, native, wait=True)
        return type(v), v
    except MathError:
        return "error"


def same(text):
    a, b = outcome(text, True), outcome(text, False)
    assert a == b, text


def tree(rng, depth):
    if depth == 0 or rng.random() < .15:
        return rng.choice([rng.choice(EDGE), str(rng.randint(0, 30)), f"{rng.randint(0, 99)}.{rng.randint(0, 99)}"])
    sub = lambda: tree(rng, depth - 1)
    k = rng.random()
    if k < .5:
        return f"({sub()}{rng.choice(BINARY)}{sub()})"
    if k < .6:
        return f"(-{sub()})"
    if k < .88:
        return f"{rng.choice(F1)}({sub()})"
    return f"{rng.choice(F2)}({sub()},{sub()})"


def test_every_operation_on_edge_values():
    signed = EDGE + [f"(-{x})" for x in EDGE]
    for f in F1:
        for x in signed:
            same(f"{f}({x})")
    # Grouped by operation, so that shapes stay in the cache.
    for form in [f"{{}}{op}{{}}" for op in BINARY] + [f"{f}({{}},{{}})" for f in F2]:
        for x in signed:
            for y in signed:
                same(form.format(x, y))


@pytest.mark.parametrize("depth,count", [(2, 700), (3, 500), (4, 150)])
def test_random_expressions(depth, count):
    rng = random.Random(depth)
    for _ in range(count):
        same(tree(rng, depth)[:200])


def test_every_operation_really_runs_natively():
    args = {"acosh": "2", "fib": "9", "fact": "5", "factorial": "5", "gamma": "5"}
    for f in F1:
        t = maths.Parser(f"{f}({args.get(f, '0.5')})").parse()
        assert (jit.run(t, wait=True) is None) == (f == "lgamma"), f
    for text in [f"9{op}2" for op in BINARY] + [f"{f}(9,2)" for f in F2] + ["-9+0", "9!", "1/3+0.25"]:
        assert jit.run(maths.Parser(text).parse(), wait=True) is not None, text


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("text,want", [
    ("0^0", 1), ("0**0", 1), ("pow(0,0)", 1), ("0.0^0", 1), ("(1-1)^(2-2)", 1), ("0^0^0", 0), ("0^(0^0)", 0), ("(0^0)^0", 1),
    ("0^0^0^0", 1), ("phi^2-phi", 1), ("PHI*2-sqrt(5)", 1), ("tau/pi", 2), ("ln(e)", 1), ("floor(pi)", 3), ("floor(e)", 2),
    ("floor(tau)", 6), ("floor(phi)", 1)])
def test_constants_and_zero_powers(text, want, native):
    assert maths.as_int(maths.evaluate(text, native, wait=True)) == want
    if native:
        assert jit.run(maths.Parser(text).parse(), wait=True) == want


def test_overflow_goes_to_the_interpreter():
    t = maths.Parser("9223372036854775807+1").parse()
    assert jit.run(t, wait=True) is None and maths.evaluate("9223372036854775807+1") == 2**63


@pytest.fixture
def builds(monkeypatch):
    """Empty cache, plus a list of the shapes that get compiled."""
    jit.worker.submit(int).result()
    jit.cache.clear()
    monkeypatch.setattr(jit, "compiles", 0)
    seen, build = [], jit.build
    monkeypatch.setattr(jit, "build", lambda key: seen.append(key) or build(key))
    return seen


def test_same_shape_is_compiled_once_in_the_background(builds):
    slow = "/".join([".5"] * 20)  # about a second of LLVM time
    t = time.perf_counter()
    first = maths.evaluate(slow)
    assert time.perf_counter() - t < 0.1
    jit.worker.submit(int).result()
    assert maths.evaluate(slow) == first == jit.run(maths.Parser(slow).parse())
    for i in range(1, 50):
        assert maths.evaluate(f"{i}*3+{i}") == i * 4
    jit.worker.submit(int).result()
    assert jit.run(maths.Parser("5*3+5").parse()) == 20
    assert len(builds) == 2 and not jit.pending


def test_cache_and_queue_are_bounded(builds, monkeypatch):
    monkeypatch.setattr(jit, "MAX_CACHED", 3)
    for n in range(2, 12):
        maths.evaluate("+".join("1" * n))
        assert len(jit.pending) <= jit.MAX_PENDING
    for n in range(2, 12):
        assert maths.evaluate("+".join("1" * n), wait=True) == n
    jit.worker.submit(int).result()
    assert len(jit.cache) == 3


def test_total_compiles_are_capped(builds, monkeypatch):
    monkeypatch.setattr(jit, "compiles", jit.MAX_COMPILES - 1)
    for text, want in (("1+2", 3), ("1+2+3", 6), ("1+2+3+4", 10)):
        assert maths.evaluate(text) == want
        jit.worker.submit(int).result()
    assert len(builds) == 1 and maths.evaluate("1+2") == 3


def test_compiler_failure_falls_back(monkeypatch):
    jit.cache.clear()
    monkeypatch.setattr(jit, "build", lambda key: 1 / 0)
    assert maths.evaluate("3+4", wait=True) == maths.evaluate("3+4") == 7
    jit.cache.clear()


def test_plain_numbers_skip_the_compiler(builds):
    maths.evaluate("123")
    assert not builds and not jit.pending
