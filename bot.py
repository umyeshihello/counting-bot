"""Discord counting bot. Python and bash only ever run in sandbox.py microVMs."""
import asyncio, logging, os, re, time

import discord
from discord.ext import commands, tasks

import maths
from game import CLAIM_EVERY, Game, output_number, parse_code, parse_number
from sandbox import Sandbox, SandboxError

log = logging.getLogger("counting")
PREFIX = os.environ.get("PREFIX", "c!")
NOBODY = discord.AllowedMentions.none()
DURATION = re.compile(r"([0-9]{1,5})([smhd])")
UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

HELP = """**Count up from 1, one number per message. Nobody may go twice in a row.**
A mistake costs a save (yours first, then the server's). With no saves, the count resets.

**Ways to count**
`7` or maths: `3!+1`, `sqrt(49)`, `fib(6)-1` (functions are listed in the README)
One-liners: `py: print(3+4)`, `$ echo $((3+4))`
A whole message that is a \\`\\`\\`py or \\`\\`\\`bash block
Code must print just the number and exit 0. Each run gets a new VM: 1 core, 500 MB, 15 s, internet.

**Commands** (`{p}` or `/`)
`calc` `py` `bash` `user` `server` `stats`
`cs` current scores, `lb` high scores, `tlb` total scores, `ulb` users, `slb` users here
`claim` half a save every 12 h, `donatesave`, `transfersave @user`

**Admin**
`channel` `disablemaths on/off` `disablecode on/off` `numbersonly on/off`
`failrole [@role] [30m/12h/7d]`"""


class Busy(Exception):
    pass


def tenths(n):
    return f"{n / 10:g}"


def block(text, limit):
    text = text.rstrip().replace("```", "`\u200b`\u200b`")
    if len(text) > limit:
        text = text[:limit] + "\n[cut]"
    return f"```\n{text}\n```"


def describe(r):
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


class CountingBot(commands.Bot):
    def __init__(self, game, sandbox):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(lambda _bot, m: m.content[:len(PREFIX)] if m.content.lower().startswith(PREFIX.lower()) else PREFIX,
                         intents=intents, help_command=None, allowed_mentions=NOBODY)
        self.game, self.sandbox = game, sandbox
        self.locks, self.running = {}, set()

    async def setup_hook(self):
        await self.add_cog(Commands(self))
        self.expire_failroles.start()
        await self.tree.sync()

    async def on_ready(self):
        log.info("ready as %s in %d servers", self.user, len(self.guilds))

    async def run_code(self, uid, lang, code):
        if uid in self.running:
            raise Busy("You already have a program running.")
        self.running.add(uid)
        try:
            return await self.sandbox.run(lang, code)
        finally:
            self.running.discard(uid)

    # ---- counting ----

    async def on_message(self, message):
        if message.author.bot or message.guild is None:
            return
        if message.content.lower().startswith(PREFIX.lower()):
            await self.process_commands(message)
        elif message.type in (discord.MessageType.default, discord.MessageType.reply):
            if self.game.guild(message.guild.id)["channel"] == message.channel.id:
                await self.count(message)

    async def evaluate(self, message, job):
        await self.react(message, "\N{HOURGLASS WITH FLOWING SAND}")
        try:
            return await self.run_code(message.author.id, *job)
        except (Busy, SandboxError) as e:
            return e
        except Exception as e:
            log.exception("evaluation failed")
            return SandboxError(str(e))

    async def count(self, message):
        gid, uid = message.guild.id, message.author.id
        g = self.game.guild(gid)
        job = parse_code(message.content) if g["code"] else None
        # Programs start at once, but the FIFO lock settles results in message order.
        # Nothing may be awaited between here and acquiring the lock.
        task = asyncio.create_task(self.evaluate(message, job)) if job else None
        async with self.locks.setdefault(gid, asyncio.Lock()):
            result = await task if task else None
            if isinstance(result, Exception):
                outcome = None
            else:
                number = output_number(result) if job else parse_number(message.content, bool(g["maths"]))
                if self.game.guild(gid)["channel"] != message.channel.id:
                    return
                outcome = self.game.play(gid, uid, number, message.id)
        if task:
            await self.unreact(message, "\N{HOURGLASS WITH FLOWING SAND}")
        if outcome is None:
            if isinstance(result, SandboxError):
                log.error("sandbox: %s", result)
                result = "The VM couldn't run that."
            await self.say(message, f"\N{WARNING SIGN} {result} Your message was not counted, and the count is safe.")
            return
        await self.announce(message, outcome, result, number)

    async def announce(self, message, o, result, number):
        me, extra = message.author.mention, ""
        if result:
            extra = f"\nYour code printed **{number}**." if number is not None else "\n" + describe(result)
        if o.kind == "ignored":
            if result:
                await self.say(message, "\N{WARNING SIGN} Not counted: code must print one whole number and exit 0.\n" + describe(result))
        elif o.kind == "ok":
            await self.react(message, "\N{BALLOT BOX WITH CHECK}\ufe0f" if o.record else "\N{WHITE HEAVY CHECK MARK}")
            if o.count == 100:
                await self.react(message, "\N{HUNDRED POINTS SYMBOL}")
            if result:
                await self.say(message, f"**{o.count}** ({result.run_ms} ms, VM started in {result.boot_ms} ms)")
        elif o.kind == "zero":
            await self.react(message, "\N{WARNING SIGN}\ufe0f")
            await self.say(message, f"{o.reason}. The next number is **1**. No stats changed, since the count is 0.{extra}")
        elif o.kind in ("saved", "guild_saved"):
            whose = "your saves" if o.kind == "saved" else "the server's saves"
            await self.react(message, "\N{WARNING SIGN}\ufe0f")
            await self.say(message, f"{me} {o.reason}! Used 1 of {whose}, **{tenths(o.saves)}** left. The next number is **{o.count + 1}**.{extra}")
        else:
            await self.react(message, "\N{CROSS MARK}")
            await self.say(message, f"{me} RUINED IT AT **{o.was}**!! {o.reason}. The next number is **1**.{extra}")
            await self.give_failrole(message)

    async def react(self, message, emoji):
        try:
            await message.add_reaction(emoji)
        except discord.HTTPException as e:
            log.warning("reaction failed: %s", e)

    async def unreact(self, message, emoji):
        try:
            await message.remove_reaction(emoji, self.user)
        except discord.HTTPException:
            pass

    async def say(self, message, text):
        try:
            await message.channel.send(text[:2000], allowed_mentions=NOBODY, suppress_embeds=True,
                                       reference=message.to_reference(fail_if_not_exists=False))
        except discord.HTTPException as e:
            log.warning("send failed: %s", e)

    async def moved(self, channel_id, guild_id, message_id, verb):
        """The last number was deleted or edited: tell people where the count stands."""
        if guild_id is None:
            return
        g = self.game.guild(guild_id)
        if g["last_msg"] == message_id and g["channel"] == channel_id:
            self.game.set(guild_id, last_msg=None)
            channel = self.get_channel(channel_id)
            if channel:
                try:
                    await channel.send(f"\N{WARNING SIGN} <@{g['last_user']}> {verb} their count of **{g['count']}**. "
                                       f"The next number is **{g['count'] + 1}**.")
                except discord.HTTPException as e:
                    log.warning("send failed: %s", e)

    async def on_raw_message_delete(self, p):
        await self.moved(p.channel_id, p.guild_id, p.message_id, "deleted")

    async def on_message_edit(self, before, after):
        if before.content != after.content and after.guild:
            await self.moved(after.channel.id, after.guild.id, after.id, "edited")

    # ---- fail role ----

    async def give_failrole(self, message):
        g = self.game.guild(message.guild.id)
        role = g["failrole"] and message.guild.get_role(g["failrole"])
        if not role:
            return
        try:
            await message.author.add_roles(role, reason="Ruined the count")
        except discord.HTTPException as e:
            log.warning("fail role: %s", e)
            await self.say(message, "I couldn't give the fail role. I need Manage Roles and a role above it.")
            return
        if g["failrole_secs"]:
            self.game.db.execute("INSERT OR REPLACE INTO failroles VALUES(?,?,?,?)", (
                message.guild.id, message.author.id, role.id, int(time.time()) + g["failrole_secs"]))

    @tasks.loop(seconds=20)
    async def expire_failroles(self):
        for r in self.game.q("SELECT * FROM failroles WHERE expires<=?", int(time.time())):
            guild = self.get_guild(r["guild"])
            if guild is None or guild.unavailable:
                continue
            try:
                await self.http.remove_role(r["guild"], r["user"], r["role"], reason="Fail role expired")
            except (discord.NotFound, discord.Forbidden) as e:
                log.warning("fail role removal: %s", e)
            except (discord.HTTPException, OSError):
                continue  # temporary: retry next time
            self.game.db.execute("DELETE FROM failroles WHERE guild=? AND user=? AND role=?",
                                 (r["guild"], r["user"], r["role"]))

    @expire_failroles.before_loop
    async def _wait(self):
        await self.wait_until_ready()

    async def on_command_error(self, ctx, error):
        error = getattr(error, "original", error)
        error = getattr(error, "original", error)
        if isinstance(error, commands.CommandNotFound):
            return
        if isinstance(error, Busy):
            text = str(error)
        elif isinstance(error, SandboxError):
            log.error("sandbox: %s", error)
            text = "The VM couldn't run that. Try again."
        elif isinstance(error, maths.MathError):
            text = f"Can't work that out: {error}"
        elif isinstance(error, (commands.CommandError, discord.app_commands.AppCommandError)):
            text = str(error)
        else:
            log.error("command failed", exc_info=error)
            text = "Something went wrong."
        try:
            await ctx.send(text[:1900], ephemeral=True)
        except discord.HTTPException as e:
            log.warning("send failed: %s", e)


def admin():
    def wrap(f):
        f = discord.app_commands.default_permissions(administrator=True)(f)
        return commands.has_guild_permissions(administrator=True)(f)
    return wrap


class Commands(commands.Cog):
    def __init__(self, bot):
        self.bot, self.game = bot, bot.game

    async def cog_check(self, ctx):
        if ctx.guild is None:
            raise commands.NoPrivateMessage()
        return True

    async def board(self, ctx, title, sql, args, page, line):
        page = max(1, min(page, 10**6))
        rows = self.game.q(sql + " LIMIT 10 OFFSET ?", *args, (page - 1) * 10)
        text = "\n".join(f"**{i}.** {line(r)}" for i, r in enumerate(rows, (page - 1) * 10 + 1))
        await ctx.send(embed=discord.Embed(title=f"{title}, page {page}", description=text or "Nothing here yet."))

    def name(self, gid):
        g = self.bot.get_guild(gid)
        return discord.utils.escape_markdown(g.name) if g else "Unknown server"

    @commands.hybrid_command(description="How to count, and every command")
    async def help(self, ctx):
        await ctx.send(HELP.replace("{p}", PREFIX))

    @commands.hybrid_command(description="Evaluate a mathematical expression")
    async def calc(self, ctx, *, expression: str):
        await ctx.send(f"**{maths.show(maths.evaluate(expression))}**"[:2000])

    async def execute(self, ctx, lang, code):
        code = code.strip()
        if m := re.fullmatch(r"```(?:[a-z0-9]+[ \t]*\n)?(.*?)```", code, re.S | re.I):
            code = m[1]
        await ctx.defer()
        await ctx.send(describe(await self.bot.run_code(ctx.author.id, lang, code))[:2000], suppress_embeds=True)

    @commands.hybrid_command(aliases=["python"], description="Run Python in a new VM without counting")
    async def py(self, ctx, *, code: str):
        await self.execute(ctx, "python", code)

    @commands.hybrid_command(aliases=["sh"], description="Run bash in a new VM without counting")
    async def bash(self, ctx, *, code: str):
        await self.execute(ctx, "bash", code)

    @commands.hybrid_command(description="Current scores")
    async def cs(self, ctx, page: int = 1):
        await self.board(ctx, "Current scores", "SELECT * FROM guilds WHERE count>0 ORDER BY count DESC, id", (), page,
                         lambda r: f"{self.name(r['id'])}: **{r['count']}**")

    @commands.hybrid_command(description="High scores")
    async def lb(self, ctx, page: int = 1):
        await self.board(ctx, "High scores", "SELECT * FROM guilds WHERE high>0 ORDER BY high DESC, id", (), page,
                         lambda r: f"{self.name(r['id'])}: **{r['high']}**")

    @commands.hybrid_command(description="Total numbers counted per server")
    async def tlb(self, ctx, page: int = 1):
        await self.board(ctx, "Total scores", "SELECT * FROM guilds WHERE total>0 ORDER BY total DESC, id", (), page,
                         lambda r: f"{self.name(r['id'])}: **{r['total']}**")

    @commands.hybrid_command(description="Top users everywhere")
    async def ulb(self, ctx, page: int = 1):
        await self.board(ctx, "Top users", "SELECT user, sum(correct) c, sum(wrong) w FROM members GROUP BY user "
                         "ORDER BY c-w DESC, user", (), page,
                         lambda r: f"<@{r['user']}>: **{r['c'] - r['w']}** ({r['c']} right, {r['w']} wrong)")

    @commands.hybrid_command(description="Top users in this server")
    async def slb(self, ctx, page: int = 1):
        await self.board(ctx, "Top users here", "SELECT user, correct c, wrong w FROM members WHERE guild=? "
                         "ORDER BY c-w DESC, user", (ctx.guild.id,), page,
                         lambda r: f"<@{r['user']}>: **{r['c'] - r['w']}** ({r['c']} right, {r['w']} wrong)")

    @commands.hybrid_command(description="A user's stats")
    async def user(self, ctx, user: discord.User = None):
        user = user or ctx.author
        s = self.game.q("SELECT coalesce(sum(correct),0) c, coalesce(sum(wrong),0) w, coalesce(max(best),0) b "
                        "FROM members WHERE user=?", user.id)[0]
        rate = f"{100 * s['c'] / (s['c'] + s['w']):.2f}%" if s["c"] + s["w"] else "n/a"
        e = discord.Embed(title=user.display_name)
        for k, v in (("Score", s["c"] - s["w"]), ("Right", s["c"]), ("Wrong", s["w"]), ("Accuracy", rate),
                     ("Highest number", s["b"]), ("Saves", tenths(self.game.user(user.id)["saves"]) + "/3")):
            e.add_field(name=k, value=str(v))
        await ctx.send(embed=e)

    @commands.hybrid_command(description="This server's stats")
    async def server(self, ctx):
        g = self.game.guild(ctx.guild.id)
        onoff = lambda v: "on" if v else "off"
        e = discord.Embed(title=ctx.guild.name)
        for k, v in (("Current number", g["count"]), ("Last counted by", f"<@{g['last_user']}>" if g["last_user"] else "nobody"),
                     ("High score", f"{g['high']}" + (f" (<t:{g['high_at']}:R>)" if g["high_at"] else "")),
                     ("Total counted", g["total"]), ("Saves", tenths(g["saves"]) + "/2"),
                     ("Channel", f"<#{g['channel']}>" if g["channel"] else "not set"),
                     ("Maths", onoff(g["maths"])), ("Code", onoff(g["code"])), ("Numbers only", onoff(g["numbersonly"]))):
            e.add_field(name=k, value=str(v))
        await ctx.send(embed=e)

    @commands.hybrid_command(description="Bot statistics")
    async def stats(self, ctx):
        total = self.game.q("SELECT coalesce(sum(total),0) t FROM guilds")[0]["t"]
        await ctx.send(f"{len(self.bot.guilds)} servers, {total} numbers counted, {self.bot.sandbox.total} VMs run since "
                       f"startup, {self.bot.latency * 1000:.0f} ms latency")

    @commands.hybrid_command(aliases=["vote"], description="Claim half a save every 12 hours")
    async def claim(self, ctx):
        ok, saves, wait = self.game.claim(ctx.author.id)
        if ok:
            text = f"Claimed 0.5 of a save. You have **{tenths(saves)}/3**. Next claim <t:{int(time.time()) + CLAIM_EVERY}:R>."
        elif wait:
            text = f"You have **{tenths(saves)}/3** saves. Next claim <t:{int(time.time()) + wait}:R>."
        else:
            text = "You already have the maximum of 3 saves."
        await ctx.send(text)

    @commands.hybrid_command(description="Give one of your saves to the server (adds 0.2)")
    async def donatesave(self, ctx):
        err = self.game.donate(ctx.guild.id, ctx.author.id)
        await ctx.send(err or f"Donated. The server has **{tenths(self.game.guild(ctx.guild.id)['saves'])}/2** saves.")

    @commands.hybrid_command(description="Send one save to a user (they receive 0.5)")
    async def transfersave(self, ctx, user: discord.User):
        err = "Bots can't count." if user.bot else self.game.transfer(ctx.author.id, user.id)
        await ctx.send(err or f"Sent. {user.mention} has **{tenths(self.game.user(user.id)['saves'])}/3** saves.")

    @commands.hybrid_command(description="Count in this channel")
    @admin()
    async def channel(self, ctx):
        self.game.set(ctx.guild.id, channel=ctx.channel.id)
        await ctx.send(f"Counting happens here now. The next number is **{self.game.guild(ctx.guild.id)['count'] + 1}**.")

    @commands.hybrid_command(description="Turn counting with maths off (on = disabled)")
    @admin()
    async def disablemaths(self, ctx, disabled: bool = True):
        self.game.set(ctx.guild.id, maths=not disabled)
        await ctx.send(f"Counting with maths is **{'off' if disabled else 'on'}**.")

    @commands.hybrid_command(description="Turn counting with code off (on = disabled)")
    @admin()
    async def disablecode(self, ctx, disabled: bool = True):
        self.game.set(ctx.guild.id, code=not disabled)
        await ctx.send(f"Counting with code is **{'off' if disabled else 'on'}**.")

    @commands.hybrid_command(description="Make every non-number message ruin the count")
    @admin()
    async def numbersonly(self, ctx, enabled: bool = True):
        self.game.set(ctx.guild.id, numbersonly=enabled)
        await ctx.send(f"Numbers-only mode is **{'on' if enabled else 'off'}**.")

    @commands.hybrid_command(description="Role for people who ruin the count; leave empty to disable")
    @admin()
    async def failrole(self, ctx, role: discord.Role = None, timeout: str = None):
        secs = None
        if timeout:
            m = DURATION.fullmatch(timeout.lower())
            if not m or int(m[1]) == 0:
                raise commands.BadArgument("Timeout looks like `30m`, `12h` or `7d`.")
            secs = int(m[1]) * UNITS[m[2]]
        if role and (role.is_default() or role.managed or role >= ctx.guild.me.top_role):
            raise commands.BadArgument("I can't assign that role. Pick a normal role below my own.")
        self.game.set(ctx.guild.id, failrole=role.id if role else None, failrole_secs=secs)
        await ctx.send(f"Fail role set to {role.mention}{f' for {timeout}' if secs else ''}." if role else "Fail role disabled.")


async def main():
    discord.utils.setup_logging()
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise SystemExit("Set DISCORD_TOKEN in .env")
    sandbox = Sandbox()
    await sandbox.start()
    async with CountingBot(Game(os.environ.get("DB", "counting.db")), sandbox) as bot:
        await bot.start(token)


if __name__ == "__main__":
    asyncio.run(main())
