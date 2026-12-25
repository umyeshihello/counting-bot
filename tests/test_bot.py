"""Rules, parsing and the Discord layer with a fake sandbox and fake messages."""
import asyncio
import itertools
import math
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

import maths
from bot import Commands, CountingBot, describe
from game import Game, Outcome, output_number, parse_code, parse_number
from sandbox import Result, Sandbox, SandboxError

ids = itertools.count(1000)


@pytest.mark.parametrize(("text", "value"), [
    ("1", 1), (" 12 ", 12), ("1+1", 2), ("2^3-1", 7), ("2**3", 8), ("-2^2", -4), ("2^-1*4", 2), ("3!+1", 7),
    ("sqrt(49)", 7), ("10/4", None), ("10/5", 2), ("0.1+0.2", None), ("0.1*30", 3), ("7//2", 3), ("7%4", 3),
    ("0x10", 16), ("(1+2)*3", 9), ("log(1000)", 3), ("gcd(12,18)", 6), ("6\N{MULTIPLICATION SIGN}7", 42),
    ("sin(pi/2)", 1), ("2^3^2", 512),
    ("hello", None), ("", None), ("5 people", None), ("1/0", None), ("9^9^9^9", None), ("9999!", None),
    ("(" * 150, None), ("2^0.5", None), ("(-8)^0.5", None), ("0^-1", None), ("<@123>", None), ("1 2", None),
    ("__import__('os')", None), ("sqrt(-1)", None), ("\u0663", None), ("9" * 300, None), ("((9^3000)^3)", None),
    ("1^99999999", 1),
])
def test_numbers(text: str, value: int | None) -> None:
    assert parse_number(text) == value


@pytest.mark.parametrize(("text", "want"), [
    ("abs(-3)", 3), ("acos(0.5)", math.acos(.5)), ("acosh(2)", math.acosh(2)), ("asin(0.5)", math.asin(.5)),
    ("asinh(2)", math.asinh(2)), ("atan(2)", math.atan(2)), ("atan2(1,-2)", math.atan2(1, -2)), ("atanh(0.5)", math.atanh(.5)),
    ("cbrt(27)", 3), ("cbrt(-8)", -2), ("cbrt(2)", 2 ** (1 / 3)), ("cbrt((10^40+1)^3)", 10**40 + 1), ("ceil(2.1)", 3),
    ("cos(2)", math.cos(2)), ("cosh(2)", math.cosh(2)), ("exp(2)", math.exp(2)), ("expm1(2)", math.expm1(2)),
    ("fact(5)", 120), ("fib(0)", 0), ("fib(1)", 1), ("fib(10)", 55), ("fib(100)", 354224848179261915075),
    ("floor(-2.1)", -3), ("gamma(5)", 24), ("gamma(0.5)", math.sqrt(math.pi)), ("gcd(12,18)", 6), ("hypot(3,4)", 5),
    ("hypot(1,1)", math.sqrt(2)), ("lcm(4,6)", 12), ("lgamma(10.5)", math.lgamma(10.5)), ("ln(e)", 1), ("ln(10)", math.log(10)),
    ("log(100)", 2), *[(f"log{n}({n}^7)", 7) for n in range(2, 11)], ("log7(5)", math.log(5, 7)), ("log2(2^5000)", 5000),
    ("log1p(2)", math.log1p(2)), ("radians(90)", math.pi / 2), ("round(2.5)", 3), ("round(-2.5)", -3), ("round(2.4)", 2),
    ("sign(-9)", -1), ("sign(0)", 0), ("sign(pi)", 1), ("sin(2)", math.sin(2)), ("sinh(2)", math.sinh(2)), ("sqrt(144)", 12),
    ("tan(2)", math.tan(2)), ("tanh(0.5)", math.tanh(.5)), ("trunc(-2.9)", -2), ("7+2", 9), ("7-9", -2), ("-3", -3),
    ("7*2", 14), ("8/2", 4), ("7%4", 3), ("2^10", 1024), ("FIB( 5 ) + log3(9)", 7),
])
def test_functions(text: str, want: float) -> None:
    got = maths.evaluate(text)
    assert got == want if isinstance(want, int) else math.isclose(got, want, rel_tol=1e-12)


@pytest.mark.parametrize("text", ["acos(2)", "acosh(0)", "atanh(1)", "fact(-1)", "fact(1.5)", "fib(-1)", "fib(99999)", "fib(0.5)",
    "gamma(0)", "gamma(-1)", "gamma(5000)", "exp(9999)", "ln(0)", "log5(-1)", "log1p(-1)", "gcd(1.5,2)", "lcm(1,0.5)", "7%0",
    "hypot(3)", "sin(1,2)", "sin()", "log11(5)", "sin"])
def test_bad_function_calls(text: str) -> None:
    with pytest.raises(maths.MathError):
        maths.evaluate(text)


def test_maths_can_be_disabled() -> None:
    assert parse_number("5", False) == 5 and parse_number("4+1", False) is None


@pytest.mark.parametrize(("text", "want"), [
    ("```py\nprint(1)\n```", ("python", "print(1)")), ("```bash\necho 1```", ("bash", "echo 1")),
    ("```SH\necho 1\n```", ("bash", "echo 1")), ("py: print(1)", ("python", "print(1)")),
    ("py: `print(1)`", ("python", "print(1)")), ("$ echo 1", ("bash", "echo 1")), ("bash: echo `echo 1`", ("bash",
    "echo `echo 1`")),
    ("```\n1\n```", None), ("```js\n1\n```", None), ("$5", None), ("hi ```py\n1\n```", None), ("```py\n\n```", None), ("5", None),
])
def test_code_parsing(text: str, want: tuple[str, str] | None) -> None:
    assert parse_code(text) == want


@pytest.mark.parametrize(("out", "exit", "to", "want"), [("5\n", 0, False, 5), ("5.0", 0, False, 5), ("5.5", 0, False, None),
    ("5", 1, False, None), ("5", 0, True, None), ("5 6", 0, False, None), ("", 0, False, None), ("9" * 4000, 0, False, None)])
def test_output(out: str, exit: int, to: bool, want: int | None) -> None:
    assert output_number(Result(out, "", exit, to, False)) == want


@pytest.fixture
def game() -> Game:
    return Game(":memory:")


def test_rules(game: Game) -> None:
    def p(u: int, n: int | None) -> Outcome:
        return game.play(1, u, n, 0)

    assert p(1, 5).kind == "zero" and p(1, None).kind == "ignored"
    assert [p(1, 1).kind, p(2, 2).kind, p(1, 3).kind] == ["ok"] * 3
    o = p(1, 4)
    assert (o.kind, o.was) == ("ruined", 3) and "in a row" in o.reason
    assert not p(1, 1).record and p(2, 7).kind == "ruined"
    g = game.guild(1)
    assert (g["count"], g["high"], g["total"]) == (0, 3, 4)


class FakeVM(Sandbox):
    def __init__(self) -> None:
        self.total = 0

    async def run(self, lang: str, code: str) -> Result:
        delay, out = code.split("|")
        await asyncio.sleep(float(delay))
        if out == "boom":
            raise SandboxError("x")
        return Result(out, "", 0, False, False, 60, 5)


class FakeBot(CountingBot):
    def __init__(self, game: Game, sandbox: Sandbox) -> None:
        super().__init__(game, sandbox)
        self.sent: list[str] = []  # what ctx.send() would post


@pytest.fixture
async def bot(game: Game) -> FakeBot:
    b = FakeBot(game, FakeVM())
    b.loop = asyncio.get_running_loop()
    await b.add_cog(Commands(b))
    fake: Any = b  # replace the parts that talk to Discord
    fake._connection.user = NS(id=999, mention="<@999>")
    fake.http.send_message = AsyncMock(side_effect=lambda _c, params: b.sent.append(str(params.payload)))
    fake.http.send_typing = AsyncMock()
    fake._connection.create_message = MagicMock()
    game.set(1, channel=10)
    return b


def msg(bot: FakeBot, uid: int, content: str, admin: bool = False, channel: int = 10) -> MagicMock:
    m = MagicMock(spec=discord.Message)
    m.id, m.content, m.type, m.attachments = next(ids), content, discord.MessageType.default, []
    m.author = MagicMock(spec=discord.Member, id=uid, bot=False, mention=f"<@{uid}>", display_name=f"u{uid}")
    m.author.guild_permissions = discord.Permissions(administrator=admin)
    m.guild = MagicMock(spec=discord.Guild, id=1)
    m.guild.name = "G"
    m.channel = MagicMock(spec=discord.TextChannel, id=channel)
    m.channel.send = AsyncMock()
    m._state = bot._connection
    m.to_reference.return_value = None
    return m


async def command(bot: FakeBot, m: MagicMock) -> str:
    bot.sent.clear()
    await bot.on_message(m)
    await asyncio.sleep(0.02)  # errors are reported from their own task
    return "\n".join(bot.sent)


def said(m: MagicMock) -> str:
    return "\n".join(c.args[0] for c in m.channel.send.call_args_list)


async def test_slow_code_settles_in_message_order(bot: FakeBot, game: Game) -> None:
    a, b, c = msg(bot, 1, "py: 0.3|1"), msg(bot, 2, "$ 0.01|2"), msg(bot, 3, "3")
    await asyncio.gather(*[bot.on_message(m) for m in (a, b, c)])
    g = game.guild(1)
    assert (g["count"], g["last_user"]) == (3, 3)
    assert "**1**" in said(a) and "**2**" in said(b) and said(c) == ""


async def test_vm_failure_and_bad_output_never_ruin(bot: FakeBot, game: Game) -> None:
    await bot.on_message(msg(bot, 1, "1"))
    for text in ("py: 0|boom", "py: 0|hello"):
        m = msg(bot, 2, text)
        await bot.on_message(m)
        assert "ot counted" in said(m) and game.guild(1)["count"] == 1
    game.set(1, numbersonly=1)
    await bot.on_message(msg(bot, 2, "py: 0|boom"))
    assert game.guild(1)["count"] == 1
    m = msg(bot, 2, "py: 0|7")
    await bot.on_message(m)
    assert "RUINED" in said(m) and "**7**" in said(m) and game.guild(1)["count"] == 0


async def test_one_program_per_user(bot: FakeBot, game: Game) -> None:
    a, b = msg(bot, 1, "py: 0.2|1"), msg(bot, 1, "py: 0|2")
    await asyncio.gather(bot.on_message(a), bot.on_message(b))
    assert "already" in said(b) and game.guild(1)["count"] == 1 and not bot.running


async def test_other_channels_and_disabled_code(bot: FakeBot, game: Game) -> None:
    await bot.on_message(msg(bot, 1, "1", channel=11))
    game.set(1, code=0)
    await bot.on_message(msg(bot, 1, "py: 0|1"))
    assert game.guild(1)["count"] == 0


async def test_every_command(bot: FakeBot, game: Game) -> None:
    await bot.on_message(msg(bot, 1, "1"))
    for text, want in {"help": "15 s", "calc 2^10": "1024", "calc 1/0": "Can't", "py 0|hey": "hey", "bash ```sh\n0|yo\n```": "yo",
                       "cs": "Current", "lb": "High", "tlb": "Total", "ulb": "<@1>", "slb 1": "<@1>", "user": "100.00%",
                       "server": "High score", "stats": "VMs", "py 0|boom": "VM couldn't"}.items():
        m = msg(bot, 1, "C!" + text)
        reply = await command(bot, m)
        assert want in reply, (text, reply)
    assert game.guild(1)["count"] == 1


async def test_admin_commands(bot: FakeBot, game: Game) -> None:
    for text in ("channel", "disablemaths on", "disablecode on", "numbersonly on", "failrole"):
        m = msg(bot, 1, "c!" + text, channel=77)
        assert "permission" in await command(bot, m), text
    g = game.guild(1)
    assert (g["channel"], g["maths"], g["code"], g["numbersonly"]) == (10, 1, 1, 0)
    for text in ("channel", "disablemaths on", "disablecode on", "numbersonly on", "failrole"):
        await command(bot, msg(bot, 1, "c!" + text, admin=True, channel=77))
    g = game.guild(1)
    assert (g["channel"], g["maths"], g["code"], g["numbersonly"]) == (77, 0, 0, 1)


async def test_failrole_and_delete_notice(bot: FakeBot, game: Game, monkeypatch: pytest.MonkeyPatch) -> None:
    game.set(1, failrole=5, failrole_secs=60)
    one = msg(bot, 1, "1")
    await bot.on_message(one)
    ch = MagicMock(spec=discord.TextChannel, send=AsyncMock())
    monkeypatch.setattr(bot, "get_channel", lambda _i: ch)
    for _ in range(2):
        event = MagicMock(spec=discord.RawMessageDeleteEvent, channel_id=10, guild_id=1, message_id=one.id)
        await bot.on_raw_message_delete(event)
    ch.send.assert_awaited_once()
    m = msg(bot, 2, "9")
    m.guild.get_role.return_value = NS(id=5)
    await bot.on_message(m)
    m.author.add_roles.assert_awaited_once()
    assert len(game.q("SELECT * FROM failroles")) == 1


async def test_slash_definitions_are_valid(bot: FakeBot) -> None:
    cmds = [c.to_dict(bot.tree) for c in bot.tree.get_commands()]
    assert len(cmds) == 17 and all(len(c["description"]) <= 100 for c in cmds)


def test_output_cannot_escape_the_block() -> None:
    text = describe(Result("```@everyone```" * 200, "e" * 2000, 1, False, True))
    assert text.count("```") == 4 and len(text) <= 2000
