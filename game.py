"""Counting rules and storage. Saves are stored in tenths."""
import re, sqlite3, time
from dataclasses import dataclass

import maths

SAVE, USER_CAP, GUILD_CAP = 10, 30, 20
DONATE_GAIN, TRANSFER_GAIN = 2, 5
CLAIM_GAIN, CLAIM_EVERY = 5, 12 * 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS guilds(
  id INTEGER PRIMARY KEY, channel INTEGER, count INTEGER NOT NULL DEFAULT 0,
  high INTEGER NOT NULL DEFAULT 0, high_at INTEGER, total INTEGER NOT NULL DEFAULT 0,
  last_user INTEGER, last_msg INTEGER, saves INTEGER NOT NULL DEFAULT 0,
  maths INTEGER NOT NULL DEFAULT 1, code INTEGER NOT NULL DEFAULT 1,
  numbersonly INTEGER NOT NULL DEFAULT 0, failrole INTEGER, failrole_secs INTEGER);
CREATE TABLE IF NOT EXISTS members(
  guild INTEGER, user INTEGER, correct INTEGER NOT NULL DEFAULT 0,
  wrong INTEGER NOT NULL DEFAULT 0, best INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(guild, user));
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, saves INTEGER NOT NULL DEFAULT 0, claimed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS failroles(
  guild INTEGER, user INTEGER, role INTEGER, expires INTEGER, PRIMARY KEY(guild, user, role));
"""

LANGS = {"py": "python", "python": "python", "python3": "python",
         "bash": "bash", "sh": "bash", "shell": "bash"}
FENCE = re.compile(r"```([a-z0-9]+)[ \t]*\n(.*?)\n?```", re.S | re.I)
INLINE = re.compile(r"(py|python|bash|sh):\s*(.+)", re.S | re.I)
CODE_INT = re.compile(r"([+-]?[0-9]{1,30})(?:\.0+)?")


def parse_code(text):
    """(language, source) if the whole message is a program, else None."""
    text = text.strip()
    if m := FENCE.fullmatch(text):
        lang, src = LANGS.get(m[1].lower()), m[2]
    elif m := INLINE.fullmatch(text):
        lang, src = LANGS[m[1].lower()], m[2].strip()
        if len(src) > 2 and src[0] == src[-1] == "`" and "`" not in src[1:-1]:
            src = src[1:-1]
    elif text.startswith("$ ") and text[2:].strip():
        lang, src = "bash", text[2:]
    else:
        return None
    return (lang, src) if lang and src.strip() else None


def parse_number(text, allow_maths=True):
    """The integer a message stands for, else None."""
    text = text.strip()
    if not allow_maths and not re.fullmatch(r"[0-9]{1,200}", text):
        return None
    try:
        return maths.as_int(maths.evaluate(text))
    except maths.MathError:
        return None


def output_number(result):
    """The integer a program counted, else None."""
    if result.timed_out or result.exit != 0 or result.truncated:
        return None
    m = CODE_INT.fullmatch(result.stdout.strip())
    return int(m[1]) if m else None


@dataclass
class Outcome:
    kind: str  # ignored, ok, zero, saved, guild_saved, ruined
    count: int = 0  # the count after this message
    was: int = 0
    record: bool = False
    reason: str = ""
    saves: int = 0


class Game:
    def __init__(self, path):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def q(self, sql, *args):
        return self.db.execute(sql, args).fetchall()

    def guild(self, gid):
        self.db.execute("INSERT OR IGNORE INTO guilds(id) VALUES(?)", (gid,))
        return self.q("SELECT * FROM guilds WHERE id=?", gid)[0]

    def set(self, gid, **fields):
        self.guild(gid)
        cols = ",".join(f"{k}=?" for k in fields)  # names come from our own keyword arguments
        self.db.execute(f"UPDATE guilds SET {cols} WHERE id=?", (*fields.values(), gid))

    def user(self, uid):
        self.db.execute("INSERT OR IGNORE INTO users(id) VALUES(?)", (uid,))
        return self.q("SELECT * FROM users WHERE id=?", uid)[0]

    def play(self, gid, uid, number, msg_id):
        """Apply one message. number=None means it was not a number."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self._play(gid, uid, number, msg_id)

    def _play(self, gid, uid, number, msg_id):
        g = self.guild(gid)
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
            self.set(gid, count=nxt, total=g["total"] + 1, last_user=uid, last_msg=msg_id)
            if record:
                self.set(gid, high=nxt, high_at=int(time.time()))
            self.db.execute(
                "INSERT INTO members(guild,user,correct,best) VALUES(?,?,1,?) ON CONFLICT DO "
                "UPDATE SET correct=correct+1, best=max(best,excluded.best)", (gid, uid, nxt))
            return Outcome("ok", nxt, g["count"], record)
        if g["count"] == 0:
            return Outcome("zero", reason=reason)
        self.db.execute("INSERT INTO members(guild,user,wrong) VALUES(?,?,1) ON CONFLICT DO "
                        "UPDATE SET wrong=wrong+1", (gid, uid))
        mine = self.user(uid)["saves"]
        if mine >= SAVE:
            self.db.execute("UPDATE users SET saves=saves-? WHERE id=?", (SAVE, uid))
            return Outcome("saved", g["count"], g["count"], reason=reason, saves=mine - SAVE)
        if g["saves"] >= SAVE:
            self.set(gid, saves=g["saves"] - SAVE)
            return Outcome("guild_saved", g["count"], g["count"], reason=reason, saves=g["saves"] - SAVE)
        self.set(gid, count=0, last_user=None, last_msg=None)
        return Outcome("ruined", 0, g["count"], reason=reason)

    def claim(self, uid, now=None):
        """(granted, saves, seconds until the next claim)"""
        now, u = int(now or time.time()), self.user(uid)
        wait = u["claimed"] + CLAIM_EVERY - now
        if wait > 0:
            return False, u["saves"], wait
        if u["saves"] >= USER_CAP:
            return False, u["saves"], 0
        saves = min(USER_CAP, u["saves"] + CLAIM_GAIN)
        self.db.execute("UPDATE users SET saves=?, claimed=? WHERE id=?", (saves, now, uid))
        return True, saves, CLAIM_EVERY

    def donate(self, gid, uid):
        """Error text, or None on success."""
        if self.user(uid)["saves"] < SAVE:
            return "You need at least one full save."
        saves = self.guild(gid)["saves"]
        if saves >= GUILD_CAP:
            return "This server already has the maximum number of saves."
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("UPDATE users SET saves=saves-? WHERE id=?", (SAVE, uid))
            self.set(gid, saves=min(GUILD_CAP, saves + DONATE_GAIN))

    def transfer(self, uid, to):
        if uid == to:
            return "You can't transfer a save to yourself."
        if self.user(uid)["saves"] < SAVE:
            return "You need at least one full save."
        theirs = self.user(to)["saves"]
        if theirs >= USER_CAP:
            return "They already have the maximum number of saves."
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("UPDATE users SET saves=saves-? WHERE id=?", (SAVE, uid))
            self.db.execute("UPDATE users SET saves=? WHERE id=?",
                            (min(USER_CAP, theirs + TRANSFER_GAIN), to))
