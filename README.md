# Counting bot

A Discord counting bot where a message can also be a Python, Node.js or bash program that prints the next number.
Each program runs in its own Firecracker microVM: 1 vCPU, 500 MB RAM, 15 s limit, internet access.

## Run it
1. Create an application at https://discord.com/developers/applications. On the Bot page, turn on **Message Content Intent** and copy the token.
2. Invite it with scopes `bot applications.commands` and permissions View Channels, Send Messages, Embed Links, Read Message History, Add Reactions, plus Manage Roles if you want a fail role.
3. `./setup.sh` builds everything. Put the token in `.env`.
4. `sudo systemctl enable --now counting-bot`
5. In Discord: `c!channel` in the counting channel, then count from 1. `c!help` lists everything.

Change `PREFIX` in `.env` if the original counting bot is in the same server, since it also uses `c!`.
Set `SCOREBOARD_ENABLED=false` in `.env` to remove `cs`, `lb`, `tlb` and `ulb`, which only make sense with several servers.
Logs: `journalctl -u counting-bot -f`. Data: `counting.db`.

## How code runs
- A program can be a code block, a one-liner, or an attached `.py`, `.sh`, `.bash`, `.js`, `.mjs` or `.cjs` file under 8 MB. If a message has several, the first one runs. A file that is too big gets a 🍐 and isn't counted.
- At startup the bot boots one clean VM per slot and snapshots it. Each program gets a fresh restore, which is killed afterwards.
- There is no non-VM fallback. If a VM fails, the message isn't counted and nothing resets.
- When code in the counting channel fails or times out, the bot posts the error and deletes it after 60 seconds.
- `calc` and maths messages use a small bounded parser in `maths.py`. User text is never executed as code: the JIT only sees parsed arithmetic. So they don't need a VM.
- Two VMs run at once (`SLOTS` in `sandbox.py`, and the count passed to `network.sh`). Others queue. One program per user at a time.
- Results settle in message order, so a slow program can't be overtaken by a later message.
- VMs can reach the public internet but not the host, LAN, tailnet or each other. Mail ports are blocked, new connections are rate limited, and upload is capped at 20 Mbit/s.
- To add packages, edit `guest/Dockerfile`, rerun `setup.sh` and restart the bot.

## Maths
Operators: `x+y` `x-y` `-x` `x*y` `x/y` `x//y` `x%y` `x^y` (or `**`) `x!` and brackets. Constants: `pi` `e` `tau` `phi`. Powers group from the right, so `0^0` is 1 and `0^0^0` is `0^(0^0)` = 0.

- Rounding: `abs` `ceil` `floor` `round` `sign` `trunc`
- Roots, powers and logs: `sqrt` `cbrt` `hypot(x,y)` `pow(x,y)` `exp` `expm1` `ln` and `log` (both natural) `log2` to `log10` `log1p`
- Whole numbers: `fact` `fib` `gcd(x,y)` `lcm(x,y)`. These and `%` round their inputs first, like the original bot: `5.5%2` is `6%2`
- Trigonometry, in radians: `sin` `cos` `tan` `asin` `acos` `atan` `atan2(y,x)` `radians` and `sinh` `cosh` `tanh` `asinh` `acosh` `atanh`
- Other: `gamma` `lgamma` `min(x,y)` `max(x,y)`

When counting, any decimal is rounded to the nearest whole number: `3.42`, `10/3` and `e` all count as 3.
`calc` still shows the decimals.

Only the start of a message counts, up to the first space: `1 hello` and `1 + 2` are 1, `1+2` is 3, and `(1 + 2)` is ignored.

Halves round away from zero, and `%` takes the sign of the divisor.

### JIT
`jit.py` is a small tracing JIT for x86-64 Linux with no dependencies. `maths.py` interprets a new
expression. The second time, it notes which results are whole numbers, fractions or doubles, and compiles for those kinds:

1. **IR and optimizer:** straight-line SSA with constant folding, value numbering, algebraic simplification, dead code
   removal, and range analysis that drops overflow checks and guards that can't fail.
2. **Registers:** linear scan, with spilling and call-saved registers.
3. **Machine code:** its own x86-64 encoder. Pages are never writable and executable at once.

The code is a real Python builtin that takes and returns ints. It is looked up by the text minus its numbers, so `3+4` and
`8+9` share code and repeated shapes skip the parser. Guards check every assumption, and if one fails the interpreter
answers, so native code never changes a result. `lgamma`, non-integer `gamma`, negative `fib`, `//` on irrational numbers,
`min`/`max` of a rational and an irrational number, and anything over 64 bits are always interpreted.

See the optimized IR and machine code with `.venv/bin/python jit.py '2^3-1'`.

## Tests
Stop the bot first, since the VM tests need its slots.

    .venv/bin/python -m pytest tests/test_bot.py tests/test_jit.py
    sg kvm -c ".venv/bin/python -m pytest tests/test_vm.py"

Lint and type check (strict, configured in `pyproject.toml`):

    .venv/bin/ruff check . && .venv/bin/mypy
