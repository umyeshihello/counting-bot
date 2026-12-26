"""Discord counting bot. Python, bash and Node.js only ever run in sandbox.py microVMs."""
import asyncio
import contextlib
import logging
import os
import re
import sqlite3
import time
from collections.abc import Callable, Coroutine
from typing import Any

import discord
from discord.ext import commands, tasks

import maths
from game import Game, Outcome, output_number, parse_code, parse_number
from sandbox import Result, Sandbox, SandboxError

log = logging.getLogger("counting")
PREFIX = os.environ.get("PREFIX", "c!")
# Leaderboards that compare servers. Pointless while the bot is in only one.
SCOREBOARD_ENABLED = os.environ.get("SCOREBOARD_ENABLED", "true").strip().lower() not in ("false", "0", "no", "off")
SCOREBOARD = ("cs", "lb", "tlb", "ulb")
NOBODY = discord.AllowedMentions.none()
DURATION = re.compile(r"([0-9]{1,5})([smhd])")
ERROR_SECS = 60  # how long the "Show error" button stays up
UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

HELP = """**Count up from 1, one number per message. Nobody may go twice in a row.**
A mistake resets the count to 0.

**Ways to count**
`7` or maths: `3!+1`, `sqrt(49)`, `fib(6)-1` (functions are listed in the README)
One-liners: `py: print(3+4)`, `js: console.log(3+4)`, `$ echo $((3+4))`
A whole message that is a \\`\\`\\`py, \\`\\`\\`js or \\`\\`\\`bash block
Code must print just a number or maths, like `log10(100)`, and exit 0.
\N{WARNING SIGN}\ufe0f means it wasn't counted. If it was code, press **Show error** to see why.
Each run gets a new VM: 1 core, 500 MB, 15 s, internet.

**Commands** (`{p}` or `/`)
`calc` `py` `js` `bash` `user` `server` `stats`
{scoreboard}`slb` top users here

**Admin**
`channel` `disablemaths on/off` `disablecode on/off` `numbersonly on/off`
`failrole [@role] [30m/12h/7d]`"""


class Busy(Exception):
    pass


def block(text: str, limit: int) -> str:
    text = text.rstrip().replace("```", "`\u200b`\u200b`")
    if len(text) > limit:
        text = text[:limit] + "\n[cut]"
    return f"```\n{text}\n```"


def describe(r: Result) -> str:
    """Human summary of a VM run."""
    state = "timed out after 15 s" if r.timed_out else f"exit {r.exit}"
    parts = [f"{state}, ran {r.run_ms} ms, VM started in {r.boot_ms} ms" + (", output truncated" if r.truncated else "")]
    if r.stdout.strip():
        parts.append(block(r.stdout, 1000))
    if r.stderr.strip():
        parts.append("stderr" + block(r.stderr, 600))
    if len(parts) == 1:
        parts.append("(no output)")
    return "\n".join(parts)


def why(result: Result | Exception) -> str:
    """Why a program wasn't counted, for its author."""
    if isinstance(result, Busy):
        return str(result)
    if isinstance(result, Exception):
        return "The VM couldn't run that. Try again."
    if result.timed_out:
        reason = "it took too long"
    elif result.exit != 0:
        reason = "it failed"
    elif result.truncated:
        reason = "it printed too much"
    else:
        reason = "it must print just one whole number"
    return f"Not counted: {reason}.\n{describe(result)}"


class ErrorView(discord.ui.View):
    """Discord only allows ephemeral messages in reply to an interaction, so the author presses a button for theirs."""

    def __init__(self, uid: int, text: str) -> None:
        super().__init__(timeout=ERROR_SECS)
        self.uid, self.text = uid, text

    @discord.ui.button(label="Show error", style=discord.ButtonStyle.secondary)
    async def show(self, interaction: discord.Interaction, _button: discord.ui.Button[ErrorView]) -> None:
        if interaction.user.id != self.uid:
            await interaction.response.send_message("Only the person who ran it can see this.", ephemeral=True)
            return
        await interaction.response.send_message(self.text[:2000], ephemeral=True, allowed_mentions=NOBODY, suppress_embeds=True)
        self.stop()
        if interaction.message:
            with contextlib.suppress(discord.HTTPException):
                await interaction.message.delete()


def prefix(_bot: commands.Bot, message: discord.Message) -> str:
    """The prefix as the user typed it, since it may be in any case."""
    start = message.content[:len(PREFIX)]
    return start if start.lower() == PREFIX.lower() else PREFIX


type Ctx = commands.Context[CountingBot]
type Handler = Callable[..., Coroutine[Any, Any, None]]


class CountingBot(commands.Bot):
    def __init__(self, game: Game, sandbox: Sandbox) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(prefix, intents=intents, help_command=None, allowed_mentions=NOBODY)
        self.game, self.sandbox = game, sandbox
        self.locks: dict[int, asyncio.Lock] = {}
        self.running: set[int] = set()

    async def setup_hook(self) -> None:
        await self.add_commands()
        self.expire_failroles.start()
        await self.tree.sync()

    async def add_commands(self) -> None:
        await self.add_cog(Commands(self))
        if not SCOREBOARD_ENABLED:
            for name in SCOREBOARD:
                self.remove_command(name)  # the slash command too

    async def on_ready(self) -> None:
        log.info("ready as %s in %d servers", self.user, len(self.guilds))

    async def run_code(self, uid: int, lang: str, code: str) -> Result:
        if uid in self.running:
            raise Busy("You already have a program running.")
        self.running.add(uid)
        try:
            return await self.sandbox.run(lang, code)
        finally:
            self.running.discard(uid)

    # ---- counting ----

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return
        if message.content.lower().startswith(PREFIX.lower()):
            await self.process_commands(message)
        elif (message.type in (discord.MessageType.default, discord.MessageType.reply)
              and self.game.settings(message.guild.id).channel == message.channel.id):
            await self.count(message, message.guild)

    async def evaluate(self, message: discord.Message, job: tuple[str, str]) -> Result | Exception:
        await self.react(message, "\N{HOURGLASS WITH FLOWING SAND}")
        try:
            return await self.run_code(message.author.id, *job)
        except (Busy, SandboxError) as e:
            return e
        except Exception as e:
            log.exception("evaluation failed")
            return SandboxError(str(e))

    async def count(self, message: discord.Message, guild: discord.Guild) -> None:
        gid, uid = guild.id, message.author.id
        settings = self.game.settings(gid)
        job = parse_code(message.content) if settings.code else None
        # Programs start at once, but the FIFO lock settles results in message order.
        # Nothing may be awaited before acquiring the lock, here or in on_message.
        task = asyncio.create_task(self.evaluate(message, job)) if job else None
        async with self.locks.setdefault(gid, asyncio.Lock()):
            result = await task if task else None
            if self.game.settings(gid).channel != message.channel.id:
                return
            outcome = number = None
            if not isinstance(result, Exception):
                number = output_number(result, settings.maths) if result else parse_number(message.content, settings.maths)
                outcome = await self.game.play(gid, uid, number, message.id)
        if task:
            await self.unreact(message, "\N{HOURGLASS WITH FLOWING SAND}")
        if outcome and not isinstance(result, Exception):
            await self.announce(message, guild, outcome, result, number)
            return
        if isinstance(result, SandboxError):
            log.error("sandbox: %s", result)
        await self.react(message, "\N{WARNING SIGN}\ufe0f")  # not counted, and the count is safe
        if result:
            await self.offer_error(message, result)

    async def announce(self, message: discord.Message, guild: discord.Guild, o: Outcome,
                       result: Result | None, number: int | None) -> None:
        """React to every outcome, but only reply to a mistake or failed code."""
        me, extra = message.author.mention, ""
        if result:
            extra = f"\nYour code's answer was **{number}**." if number is not None else "\n" + describe(result)
        if o.kind == "ignored":
            if result:
                await self.react(message, "\N{WARNING SIGN}\ufe0f")
                await self.offer_error(message, result)
        elif o.kind == "ok":
            await self.react(message, "\N{BALLOT BOX WITH CHECK}\ufe0f" if o.record else "\N{WHITE HEAVY CHECK MARK}")
            if o.count == 100:
                await self.react(message, "\N{HUNDRED POINTS SYMBOL}")
        elif o.kind == "zero":
            await self.react(message, "\N{WARNING SIGN}\ufe0f")
            await self.say(message, f"{o.reason}. The next number is **1**. No stats changed, since the count is 0.{extra}")
        else:
            await self.react(message, "\N{CROSS MARK}")
            await self.say(message, f"{me} RUINED IT AT **{o.was}**!! {o.reason}. The next number is **1**.{extra}")
            await self.give_failrole(message, guild)

    async def react(self, message: discord.Message, emoji: str) -> None:
        try:
            await message.add_reaction(emoji)
        except discord.HTTPException as e:
            log.warning("reaction failed: %s", e)

    async def unreact(self, message: discord.Message, emoji: str) -> None:
        if self.user:
            with contextlib.suppress(discord.HTTPException):
                await message.remove_reaction(emoji, self.user)

    async def say(self, message: discord.Message, text: str) -> None:
        try:
            await message.channel.send(text[:2000], allowed_mentions=NOBODY, suppress_embeds=True,
                                       reference=message.to_reference(fail_if_not_exists=False))
        except discord.HTTPException as e:
            log.warning("send failed: %s", e)

    async def offer_error(self, message: discord.Message, result: Result | Exception) -> None:
        """A short-lived button that shows the author, and only them, what went wrong."""
        try:
            await message.channel.send("Your code wasn't counted.", view=ErrorView(message.author.id, why(result)),
                                       delete_after=ERROR_SECS, silent=True, allowed_mentions=NOBODY,
                                       reference=message.to_reference(fail_if_not_exists=False))
        except discord.HTTPException as e:
            log.warning("send failed: %s", e)

    async def moved(self, channel_id: int, guild_id: int | None, message_id: int, verb: str) -> None:
        """The last number was deleted or edited: tell people where the count stands."""
        if guild_id is None:
            return
        g = await self.game.forget(guild_id, channel_id, message_id)
        if g:
            channel = self.get_channel(channel_id)
            if isinstance(channel, discord.abc.Messageable):
                try:
                    await channel.send(f"\N{WARNING SIGN} <@{g['last_user']}> {verb} their count of **{g['count']}**. "
                                       f"The next number is **{g['count'] + 1}**.")
                except discord.HTTPException as e:
                    log.warning("send failed: %s", e)

    async def on_raw_message_delete(self, p: discord.RawMessageDeleteEvent) -> None:
        await self.moved(p.channel_id, p.guild_id, p.message_id, "deleted")

    async def on_message_edit(self, before: discord.Message, after: discord.Message) -> None:
        if before.content != after.content and after.guild:
            await self.moved(after.channel.id, after.guild.id, after.id, "edited")

    # ---- fail role ----

    async def give_failrole(self, message: discord.Message, guild: discord.Guild) -> None:
        g = await self.game.guild(guild.id)
        role = guild.get_role(g["failrole"]) if g["failrole"] else None
        if not role or not isinstance(message.author, discord.Member):
            return
        try:
            await message.author.add_roles(role, reason="Ruined the count")
        except discord.HTTPException as e:
            log.warning("fail role: %s", e)
            await self.say(message, "I couldn't give the fail role. I need Manage Roles and a role above it.")
            return
        if g["failrole_secs"]:
            await self.game.add_failrole(guild.id, message.author.id, role.id, int(time.time()) + g["failrole_secs"])

    @tasks.loop(seconds=20)
    async def expire_failroles(self) -> None:
        for r in await self.game.q("SELECT * FROM failroles WHERE expires<=?", int(time.time())):
            guild = self.get_guild(r["guild"])
            if guild is None or guild.unavailable:
                continue
            try:
                await self.http.remove_role(r["guild"], r["user"], r["role"], reason="Fail role expired")
            except (discord.NotFound, discord.Forbidden) as e:
                log.warning("fail role removal: %s", e)
            except (discord.HTTPException, OSError):
                continue  # temporary: retry next time
            await self.game.remove_failrole(r["guild"], r["user"], r["role"])

    @expire_failroles.before_loop
    async def _wait(self) -> None:
        await self.wait_until_ready()

    async def on_command_error(self, ctx: commands.Context[Any], error: commands.CommandError, /) -> None:
        cause: BaseException = error
        for _ in range(2):  # hybrid commands wrap the original error twice
            cause = getattr(cause, "original", cause)
        if isinstance(cause, commands.CommandNotFound):
            return
        if isinstance(cause, Busy):
            text = str(cause)
        elif isinstance(cause, SandboxError):
            log.error("sandbox: %s", cause)
            text = "The VM couldn't run that. Try again."
        elif isinstance(cause, maths.MathError):
            text = f"Can't work that out: {cause}"
        elif isinstance(cause, (commands.CommandError, discord.app_commands.AppCommandError)):
            text = str(cause)
        else:
            log.error("command failed", exc_info=cause)
            text = "Something went wrong."
        try:
            await ctx.send(text[:1900], ephemeral=True)
        except discord.HTTPException as e:
            log.warning("send failed: %s", e)


def command(description: str, *aliases: str) -> Callable[[Handler], commands.HybridCommand[Any, ..., None]]:
    """A command that works with the prefix and as a slash command."""
    return commands.hybrid_command(description=description, aliases=aliases)


def admin(handler: Handler) -> Handler:
    """Only server administrators may use the command, by prefix or slash."""
    handler = discord.app_commands.default_permissions(administrator=True)(handler)
    return commands.has_guild_permissions(administrator=True)(handler)


def guild_of(ctx: Ctx) -> discord.Guild:
    if ctx.guild is None:
        raise commands.NoPrivateMessage
    return ctx.guild


def onoff(v: object) -> str:
    return "on" if v else "off"


class Commands(commands.Cog):
    def __init__(self, bot: CountingBot) -> None:
        self.bot, self.game = bot, bot.game

    def cog_check(self, ctx: commands.Context[Any]) -> bool:
        return bool(guild_of(ctx))

    async def board(self, ctx: Ctx, title: str, sql: str, args: tuple[object, ...], page: int,
                    line: Callable[[sqlite3.Row], str]) -> None:
        page = max(1, min(page, 10**6))
        rows = await self.game.q(sql + " LIMIT 10 OFFSET ?", *args, (page - 1) * 10)
        text = "\n".join(f"**{i}.** {line(r)}" for i, r in enumerate(rows, (page - 1) * 10 + 1))
        await ctx.send(embed=discord.Embed(title=f"{title}, page {page}", description=text or "Nothing here yet."))

    def name(self, gid: int) -> str:
        g = self.bot.get_guild(gid)
        return discord.utils.escape_markdown(g.name) if g else "Unknown server"

    @command("How to count, and every command")
    async def help(self, ctx: Ctx) -> None:
        scoreboard = "`cs` current scores, `lb` high scores, `tlb` total scores, `ulb` top users everywhere\n"
        await ctx.send(HELP.replace("{p}", PREFIX).replace("{scoreboard}", scoreboard if SCOREBOARD_ENABLED else ""))

    @command("Evaluate a mathematical expression")
    async def calc(self, ctx: Ctx, *, expression: str) -> None:
        await ctx.send(f"**{maths.show(maths.evaluate(expression))}**"[:2000])

    async def execute(self, ctx: Ctx, lang: str, code: str) -> None:
        code = code.strip()
        if m := re.fullmatch(r"```(?:[a-z0-9]+[ \t]*\n)?(.*?)```", code, re.S | re.I):
            code = m[1]
        await ctx.defer()
        await ctx.send(describe(await self.bot.run_code(ctx.author.id, lang, code))[:2000], suppress_embeds=True)

    @command("Run Python in a new VM without counting", "python")
    async def py(self, ctx: Ctx, *, code: str) -> None:
        await self.execute(ctx, "python", code)

    @command("Run JavaScript with Node.js in a new VM without counting", "node")
    async def js(self, ctx: Ctx, *, code: str) -> None:
        await self.execute(ctx, "node", code)

    @command("Run bash in a new VM without counting", "sh")
    async def bash(self, ctx: Ctx, *, code: str) -> None:
        await self.execute(ctx, "bash", code)

    @command("Current scores")
    async def cs(self, ctx: Ctx, page: int = 1) -> None:
        await self.board(ctx, "Current scores", "SELECT * FROM guilds WHERE count>0 ORDER BY count DESC, id", (), page,
                         lambda r: f"{self.name(r['id'])}: **{r['count']}**")

    @command("High scores")
    async def lb(self, ctx: Ctx, page: int = 1) -> None:
        await self.board(ctx, "High scores", "SELECT * FROM guilds WHERE high>0 ORDER BY high DESC, id", (), page,
                         lambda r: f"{self.name(r['id'])}: **{r['high']}**")

    @command("Total numbers counted per server")
    async def tlb(self, ctx: Ctx, page: int = 1) -> None:
        await self.board(ctx, "Total scores", "SELECT * FROM guilds WHERE total>0 ORDER BY total DESC, id", (), page,
                         lambda r: f"{self.name(r['id'])}: **{r['total']}**")

    @command("Top users everywhere")
    async def ulb(self, ctx: Ctx, page: int = 1) -> None:
        await self.board(ctx, "Top users", "SELECT user, sum(correct) c, sum(wrong) w FROM members GROUP BY user "
                         "ORDER BY c-w DESC, user", (), page,
                         lambda r: f"<@{r['user']}>: **{r['c'] - r['w']}** ({r['c']} right, {r['w']} wrong)")

    @command("Top users in this server")
    async def slb(self, ctx: Ctx, page: int = 1) -> None:
        await self.board(ctx, "Top users here", "SELECT user, correct c, wrong w FROM members WHERE guild=? "
                         "ORDER BY c-w DESC, user", (guild_of(ctx).id,), page,
                         lambda r: f"<@{r['user']}>: **{r['c'] - r['w']}** ({r['c']} right, {r['w']} wrong)")

    @command("A user's stats")
    async def user(self, ctx: Ctx, user: discord.User | None = None) -> None:
        who = user or ctx.author
        s = (await self.game.q("SELECT coalesce(sum(correct),0) c, coalesce(sum(wrong),0) w, coalesce(max(best),0) b "
                        "FROM members WHERE user=?", who.id))[0]
        rate = f"{100 * s['c'] / (s['c'] + s['w']):.2f}%" if s["c"] + s["w"] else "n/a"
        e = discord.Embed(title=who.display_name)
        for k, v in (("Score", s["c"] - s["w"]), ("Right", s["c"]), ("Wrong", s["w"]), ("Accuracy", rate),
                     ("Highest number", s["b"])):
            e.add_field(name=k, value=str(v))
        await ctx.send(embed=e)

    @command("This server's stats")
    async def server(self, ctx: Ctx) -> None:
        g = await self.game.guild(guild_of(ctx).id)
        e = discord.Embed(title=guild_of(ctx).name)
        for k, v in (("Current number", g["count"]), ("Last counted by", f"<@{g['last_user']}>" if g["last_user"] else "nobody"),
                     ("High score", f"{g['high']}" + (f" (<t:{g['high_at']}:R>)" if g["high_at"] else "")),
                     ("Total counted", g["total"]),
                     ("Channel", f"<#{g['channel']}>" if g["channel"] else "not set"),
                     ("Maths", onoff(g["maths"])), ("Code", onoff(g["code"])), ("Numbers only", onoff(g["numbersonly"]))):
            e.add_field(name=k, value=str(v))
        await ctx.send(embed=e)

    @command("Bot statistics")
    async def stats(self, ctx: Ctx) -> None:
        total = (await self.game.q("SELECT coalesce(sum(total),0) t FROM guilds"))[0]["t"]
        await ctx.send(f"{len(self.bot.guilds)} servers, {total} numbers counted, {self.bot.sandbox.total} VMs run since "
                       f"startup, {self.bot.latency * 1000:.0f} ms latency")

    @command("Count in this channel")
    @admin
    async def channel(self, ctx: Ctx) -> None:
        await self.game.set(guild_of(ctx).id, channel=ctx.channel.id)
        g = await self.game.guild(guild_of(ctx).id)
        await ctx.send(f"Counting happens here now. The next number is **{g['count'] + 1}**.")

    @command("Turn counting with maths off (on = disabled)")
    @admin
    async def disablemaths(self, ctx: Ctx, disabled: bool = True) -> None:
        await self.game.set(guild_of(ctx).id, maths=not disabled)
        await ctx.send(f"Counting with maths is **{'off' if disabled else 'on'}**.")

    @command("Turn counting with code off (on = disabled)")
    @admin
    async def disablecode(self, ctx: Ctx, disabled: bool = True) -> None:
        await self.game.set(guild_of(ctx).id, code=not disabled)
        await ctx.send(f"Counting with code is **{'off' if disabled else 'on'}**.")

    @command("Make every non-number message ruin the count")
    @admin
    async def numbersonly(self, ctx: Ctx, enabled: bool = True) -> None:
        await self.game.set(guild_of(ctx).id, numbersonly=enabled)
        await ctx.send(f"Numbers-only mode is **{'on' if enabled else 'off'}**.")

    @command("Role for people who ruin the count; leave empty to disable")
    @admin
    async def failrole(self, ctx: Ctx, role: discord.Role | None = None, timeout: str | None = None) -> None:
        secs = None
        if timeout:
            m = DURATION.fullmatch(timeout.lower())
            if not m or int(m[1]) == 0:
                raise commands.BadArgument("Timeout looks like `30m`, `12h` or `7d`.")
            secs = int(m[1]) * UNITS[m[2]]
        if role and (role.is_default() or role.managed or role >= guild_of(ctx).me.top_role):
            raise commands.BadArgument("I can't assign that role. Pick a normal role below my own.")
        await self.game.set(guild_of(ctx).id, failrole=role.id if role else None, failrole_secs=secs)
        await ctx.send(f"Fail role set to {role.mention}{f' for {timeout}' if secs else ''}." if role else "Fail role disabled.")


async def main() -> None:
    discord.utils.setup_logging()
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise SystemExit("Set DISCORD_TOKEN in .env")
    sandbox = Sandbox()
    await sandbox.start()
    async with Game.open(os.environ.get("DB", "counting.db")) as game, CountingBot(game, sandbox) as bot:
        await bot.start(token)


if __name__ == "__main__":
    asyncio.run(main())
