# Counting bot

Discord counting bot. Messages can be numbers, maths, or Python/Node.js/bash programs run in Firecracker microVMs.

## Files
- `bot.py`: Discord layer and commands
- `game.py`: counting rules, message parsing, SQLite storage
- `maths.py`: maths parser and interpreter
- `jit.py`: compiles maths to x86-64
- `sandbox.py`: runs code in VMs from the host
- `guest/`: VM image, and `agent.py`, its PID 1
- `network.sh`, `setup.sh`: VM network; builds the image and installs the services

## Checks
    .venv/bin/ruff check . && .venv/bin/mypy
    .venv/bin/python -m pytest tests/test_bot.py tests/test_jit.py
    sg kvm -c ".venv/bin/python -m pytest tests/test_vm.py"

VM tests need the bot stopped: `sudo systemctl stop counting-bot`.

## Deploy
- Host code or `.env`: `sudo systemctl restart counting-bot`
- Anything in `guest/`: stop the bot, run `./setup.sh`, run the VM tests, start the bot

## Rules
- Never run user code outside a VM, and never `eval` maths.
- VM failures must never change the count.
- In `on_message` and `count`, await nothing before taking the server's lock, or messages get counted out of order.
- `Game` shares one connection: hold `self.lock` for every query.
- The JIT must give exactly the interpreter's answer, or bail.
- A message's number ends at the first space, even inside brackets: `1 + 2` is 1, `1+2` is 3, `(1 + 2)` is ignored.
- Code output is read whole, and must be only a number or maths.
- Counting rounds to the nearest whole number, halves away from zero. `calc` shows decimals.
- Correct numbers get a reaction, never a reply. Errors in code are shown for 60 seconds; other uncounted code only gets a warning reaction.
- Never print or commit `.env`.
