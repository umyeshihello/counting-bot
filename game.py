"""Counting rules and storage."""
import asyncio
import contextlib
import re
import sqlite3
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import asqlite

import maths
from sandbox import Result

SCHEMA = """
CREATE TABLE IF NOT EXISTS guilds(
  id INTEGER PRIMARY KEY, channel INTEGER, count INTEGER NOT NULL DEFAULT 0,
  high INTEGER NOT NULL DEFAULT 0, high_at INTEGER, total INTEGER NOT NULL DEFAULT 0,
  last_user INTEGER, last_msg INTEGER,
  maths INTEGER NOT NULL DEFAULT 1, code INTEGER NOT NULL DEFAULT 1,
  numbersonly INTEGER NOT NULL DEFAULT 0, failrole INTEGER, failrole_secs INTEGER);
CREATE TABLE IF NOT EXISTS members(
  guild INTEGER, user INTEGER, correct INTEGER NOT NULL DEFAULT 0,
  wrong INTEGER NOT NULL DEFAULT 0, best INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(guild, user));
CREATE TABLE IF NOT EXISTS failroles(
  guild INTEGER, user INTEGER, role INTEGER, expires INTEGER, PRIMARY KEY(guild, user, role));
"""

LANGS = {"py": "python", "python": "python", "python3": "python",
         "bash": "bash", "sh": "bash", "shell": "bash",
         "js": "node", "javascript": "node", "node": "node", "nodejs": "node"}
FENCE = re.compile(r"```([a-z0-9]+)[ \t]*\n(.*?)\n?```", re.S | re.I)
INLINE = re.compile(r"(py|python|bash|sh|js|node):\s*(.+)", re.S | re.I)
PLAIN = re.compile(r"[+-]?[0-9]{1,100}(\.[0-9]{1,99})?")


def parse_code(text: str) -> tuple[str, str] | None:
    """(language, source) if the whole message is a program, else None."""
    text = text.strip()
    if m := FENCE.fullmatch(text):
        lang, src = LANGS.get(m[1].lower(), ""), m[2]
    elif m := INLINE.fullmatch(text):
        lang, src = LANGS[m[1].lower()], m[2].strip()
        if len(src) > 2 and src[0] == src[-1] == "`" and "`" not in src[1:-1]:
            src = src[1:-1]
    elif text.startswith("$ ") and text[2:].strip():
        lang, src = "bash", text[2:]
    else:
        return None
    return (lang, src) if lang and src.strip() else None


def message_number(text: str, allow_maths: bool = True) -> int | None:
    """The number a message starts with, else None. It ends at the first space outside brackets: "1 + 2" is 1."""
    text, depth = text.strip(), 0
    for i, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if c.isspace() and depth <= 0:
            return parse_number(text[:i], allow_maths)
    return parse_number(text, allow_maths)


def parse_number(text: str, allow_maths: bool = True) -> int | None:
    """The number a whole text stands for, rounded to the nearest whole number, else None."""
    text = text.strip()
    if not allow_maths and not PLAIN.fullmatch(text):
        return None
    try:
        return maths.round_half_up(maths.evaluate(text))
    except maths.MathError:
        return None


def output_number(result: Result, allow_maths: bool = True) -> int | None:
    """The number a program counted, else None. It may print maths, such as log10(100)."""
    text = result.stdout.strip()
    if result.timed_out or result.exit != 0 or result.truncated or "\n" in text:
        return None
    return parse_number(text, allow_maths)


@dataclass
class Outcome:
    kind: str  # ignored, ok, zero, ruined
    count: int = 0  # the count after this message
    was: int = 0
    record: bool = False
    reason: str = ""


@dataclass
class Settings:
    """What on_message needs before it may await anything, so it is kept in memory."""
    channel: int | None = None
    maths: bool = True
    code: bool = True


class Game:
    """All storage, over one connection.

    A transaction spans several awaits, so every method holds the lock while it uses the connection.
    Methods starting with _ expect the caller to hold it.
    """

    def __init__(self, db: asqlite.Connection) -> None:
        self.db = db
        self.lock = asyncio.Lock()
        self.known: dict[int, Settings] = {}

    @classmethod
    @contextlib.asynccontextmanager
    async def open(cls, path: str) -> AsyncIterator[Game]:
        async with asqlite.connect(path) as db:
            async with db.executescript(SCHEMA):
                pass
            game = cls(db)
            for g in await db.fetchall("SELECT * FROM guilds"):
                game._remember(g)
            yield game

    def settings(self, gid: int) -> Settings:
        return self.known.get(gid) or Settings()

    def _remember(self, g: sqlite3.Row) -> None:
        self.known[g["id"]] = Settings(g["channel"], bool(g["maths"]), bool(g["code"]))

    async def _run(self, sql: str, *args: object) -> None:
        async with self.db.execute(sql, args):
            pass

    async def _guild(self, gid: int) -> sqlite3.Row:
        await self._run("INSERT OR IGNORE INTO guilds(id) VALUES(?)", gid)
        return (await self.db.fetchall("SELECT * FROM guilds WHERE id=?", gid))[0]

    async def _set(self, gid: int, **fields: int | None) -> None:
        cols = ",".join(f"{k}=?" for k in fields)  # names come from our own keyword arguments
        await self._run(f"UPDATE guilds SET {cols} WHERE id=?", *fields.values(), gid)

    async def q(self, sql: str, *args: object) -> list[sqlite3.Row]:
        async with self.lock:
            return await self.db.fetchall(sql, args)

    async def guild(self, gid: int) -> sqlite3.Row:
        async with self.lock:
            return await self._guild(gid)

    async def set(self, gid: int, **fields: int | None) -> None:
        async with self.lock:
            async with self.db.transaction():
                await self._guild(gid)
                await self._set(gid, **fields)
                g = await self._guild(gid)
            self._remember(g)

    async def forget(self, gid: int, channel: int, msg_id: int) -> sqlite3.Row | None:
        """If the message is the last number counted, forget it and return the server's row. Works once per message."""
        async with self.lock, self.db.transaction():
            g = await self._guild(gid)
            if (g["channel"], g["last_msg"]) != (channel, msg_id):
                return None
            await self._set(gid, last_msg=None)
            return g

    async def add_failrole(self, gid: int, uid: int, role: int, expires: int) -> None:
        async with self.lock:
            await self._run("INSERT OR REPLACE INTO failroles VALUES(?,?,?,?)", gid, uid, role, expires)

    async def remove_failrole(self, gid: int, uid: int, role: int) -> None:
        async with self.lock:
            await self._run("DELETE FROM failroles WHERE guild=? AND user=? AND role=?", gid, uid, role)

    async def play(self, gid: int, uid: int, number: int | None, msg_id: int) -> Outcome:
        """Apply one message. number=None means it was not a number."""
        async with self.lock, self.db.transaction():
            return await self._play(gid, uid, number, msg_id)

    async def _play(self, gid: int, uid: int, number: int | None, msg_id: int) -> Outcome:
        g = await self._guild(gid)
        if number is None and not g["numbersonly"]:
            return Outcome("ignored")
        nxt = g["count"] + 1
        if number is None:
            reason = "That is not a number"
        elif uid == g["last_user"]:
            reason = "You can't count two numbers in a row"
        elif number != nxt:
            reason = "Wrong number"
        else:
            record = nxt > g["high"]
            await self._set(gid, count=nxt, total=g["total"] + 1, last_user=uid, last_msg=msg_id)
            if record:
                await self._set(gid, high=nxt, high_at=int(time.time()))
            await self._run(
                "INSERT INTO members(guild,user,correct,best) VALUES(?,?,1,?) ON CONFLICT DO "
                "UPDATE SET correct=correct+1, best=max(best,excluded.best)", gid, uid, nxt)
            return Outcome("ok", nxt, g["count"], record)
        if g["count"] == 0:
            return Outcome("zero", reason=reason)
        await self._run("INSERT INTO members(guild,user,wrong) VALUES(?,?,1) ON CONFLICT DO "
                        "UPDATE SET wrong=wrong+1", gid, uid)
        await self._set(gid, count=0, last_user=None, last_msg=None)
        return Outcome("ruined", 0, g["count"], reason=reason)
