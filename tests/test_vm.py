"""Real microVMs. Needs KVM access and the network unit; stop the bot first."""
import asyncio
import subprocess
import time
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from sandbox import RUN, Sandbox


@pytest_asyncio.fixture(scope="session")
async def vm() -> AsyncIterator[Sandbox]:
    s = Sandbox()
    await s.start()
    yield s


async def test_languages_and_errors(vm: Sandbox) -> None:
    r = await vm.run("python", "print(6*7)")
    assert (r.stdout, r.exit, r.timed_out) == ("42\n", 0, False)
    r = await vm.run("bash", "diff <(echo a) <(echo a) && echo $((6*7)); exit 3")
    assert (r.stdout, r.exit) == ("42\n", 3)
    r = await vm.run("node", "console.log(6*7)")
    assert (r.stdout, r.stderr, r.exit) == ("42\n", "", 0)
    r = await vm.run("node", "throw new TypeError('no')")
    assert r.exit == 1 and "TypeError" in r.stderr
    r = await vm.run("python", "1/0")
    assert r.exit == 1 and "ZeroDivisionError" in r.stderr


@pytest.mark.parametrize("code", [
    "const fs = require('fs'); console.log(fs.readdirSync('/tmp').length)",
    "import fs from 'node:fs'; console.log(fs.readdirSync('/tmp').length)",
    "console.log(await Promise.resolve(1))",
    "setTimeout(() => console.log(1), 200)",
])
async def test_node_module_styles(vm: Sandbox, code: str) -> None:
    r = await vm.run("node", code)
    assert (r.stdout, r.stderr, r.exit) == ("1\n", "", 0)


@pytest.mark.parametrize(("lang", "comment", "code"), [
    ("python", "#", "print(len('\N{SNOWMAN}'))"), ("bash", "#", "x='\N{SNOWMAN}'; echo ${#x}"),
    ("node", "//", "console.log('\N{SNOWMAN}'.length)")])
async def test_eight_megabyte_programs(vm: Sandbox, lang: str, comment: str, code: str) -> None:
    line = comment + "\N{SNOWMAN}" * 33 + "\n"
    r = await vm.run(lang, line * (8_300_000 // len(line.encode())) + code)
    assert (r.stdout, r.stderr, r.exit) == ("1\n", "", 0)


async def test_node_is_contained(vm: Sandbox) -> None:
    r = await vm.run("node", "console.log(process.getuid(), require('os').cpus().length)")
    assert r.stdout == "1000 1\n"
    r = await vm.run("node", "const x = []; for (;;) x.push(new Array(1e6).fill(Math.random()))")
    assert r.timed_out or r.exit != 0
    rs = await asyncio.gather(*[vm.run("node", "console.log(Math.random(), crypto.randomUUID())") for _ in range(4)])
    assert len({w for r in rs for w in r.stdout.split()}) == 8


async def test_is_a_vm_with_the_requested_limits(vm: Sandbox) -> None:
    r = await vm.run("bash", "nproc; awk '/MemTotal/{print $2}' /proc/meminfo; id -u; uname -r; hostname")
    cpus, mem, uid, kernel, _ = r.stdout.split()
    assert cpus == "1" and 430_000 < int(mem) <= 500 * 1024 and uid == "1000"
    assert kernel != subprocess.check_output(["uname", "-r"], text=True).strip()


@pytest.mark.parametrize(("lang", "code"), [
    ("python", "print('partial', flush=True)\nwhile True: pass"),
    ("bash", "echo partial; exec sleep 100"),
    ("node", "console.log('partial'); for (;;);"),
    ("bash", "echo partial; exec >&- 2>&-; sleep 100"),
])
async def test_timeout(vm: Sandbox, lang: str, code: str) -> None:
    t = time.monotonic()
    r = await vm.run(lang, code)
    assert r.timed_out and r.stdout == "partial\n" and 14.9 < time.monotonic() - t < 18


async def test_just_under_the_timeout_is_fine(vm: Sandbox) -> None:
    r = await vm.run("bash", "sleep 14; echo 1")
    assert r.stdout == "1\n" and not r.timed_out


@pytest.mark.parametrize("code", [
    "x=[]\nwhile True: x.append(bytearray(10**7))",
    "import os\nwhile True:\n  try: os.fork()\n  except OSError: pass",
    "import sys\nwhile True: sys.stdout.write('9'*9999)",
    "open('/tmp/x','wb').write(b'0'*400_000_000)",
])
async def test_hostile_code_is_contained(vm: Sandbox, code: str) -> None:
    t = time.monotonic()
    r = await vm.run("python", code)
    assert (r.timed_out or r.exit != 0) and len(r.stdout) <= 4000 and time.monotonic() - t < 18
    assert (await vm.run("python", "print(1)")).stdout == "1\n"


async def test_background_process_does_not_delay(vm: Sandbox) -> None:
    t = time.monotonic()
    r = await vm.run("bash", "yes & sleep 100 & echo 1 >&2")
    assert r.exit == 0 and not r.timed_out and time.monotonic() - t < 5


async def test_nothing_persists(vm: Sandbox) -> None:
    await asyncio.gather(*[vm.run("bash", "echo hi >/tmp/x; echo hi >/dev/shm/x") for _ in range(4)])
    look = "ls /tmp/x /dev/shm/x 2>/dev/null; touch /usr/x || echo ro"
    for r in await asyncio.gather(*[vm.run("bash", look) for _ in range(4)]):
        assert r.stdout == "ro\n"


async def test_clones_have_fresh_randomness_and_clock(vm: Sandbox) -> None:
    rs = await asyncio.gather(*[vm.run("python", "import os,time;print(os.urandom(16).hex(),time.time())") for _ in range(8)])
    assert len({r.stdout.split()[0] for r in rs}) == 8
    assert all(abs(float(r.stdout.split()[1]) - time.time()) < 15 for r in rs)


async def test_internet_works(vm: Sandbox) -> None:
    for _ in range(vm.slots):
        r = await vm.run("bash", "curl -sS -o /dev/null -w '%{http_code}' https://example.com")
        assert r.stdout == "200", r
    r = await vm.run("python", "import requests; print(requests.get('https://pypi.org/simple/pip/').status_code)")
    assert r.stdout == "200\n", r
    r = await vm.run("node", "console.log((await fetch('https://example.com')).status)")
    assert r.stdout == "200\n", r


async def test_private_networks_are_unreachable(vm: Sandbox) -> None:
    async def hello(_: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        w.write(b"reached host")
        w.close()
    server = await asyncio.start_server(hello, "0.0.0.0", 0)
    port = server.sockets[0].getsockname()[1]
    ips = subprocess.check_output("ip -4 -o addr | awk '{print $4}' | cut -d/ -f1", shell=True, text=True).split()
    assert "10.201.0.1" in ips
    gateway = subprocess.check_output("ip -4 route show default | awk '{print $3; exit}'", shell=True, text=True).strip()
    code = f"""
import socket
for ip in {[i for i in ips if i != "127.0.0.1"]!r}:
    s = socket.socket(); s.settimeout(1)
    try: s.connect((ip, {port})); print('REACHED', ip)
    except OSError as e: print('blocked')
for ip in [{gateway!r}, '100.100.100.100', '169.254.169.254', '10.201.1.2', '10.201.0.2']:
    for p in (53, 80):
        s = socket.socket(); s.settimeout(.5)
        try: s.connect((ip, p)); print('REACHED', ip, p)
        except ConnectionRefusedError: print('self' if ip.startswith('10.201') else f'REACHED {{ip}}')
        except OSError: print('blocked')
"""
    # Control: the listener is reachable from the host itself.
    reader, w = await asyncio.open_connection("10.201.0.1", port)
    assert await reader.read() == b"reached host"
    w.close()
    r = await vm.run("python", code)
    server.close()
    assert r.exit == 0 and "blocked" in r.stdout and "REACHED" not in r.stdout, r


async def test_vsock_gives_guest_nothing(vm: Sandbox) -> None:
    r = await vm.run("python", """
import socket
for port in (5000, 5001, 1, 22):
    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM); s.settimeout(1)
    try: s.connect((2, port)); print('REACHED', port)
    except OSError: print('no')
""")
    assert r.stdout == "no\n" * 4, r


async def test_no_leftover_processes(vm: Sandbox) -> None:
    await asyncio.sleep(0.2)
    assert vm.free.qsize() == vm.slots
    assert subprocess.run(["pgrep", "-f", str(RUN)], capture_output=True).returncode == 1


async def test_cancel_frees_the_slot(vm: Sandbox) -> None:
    t = asyncio.create_task(vm.run("bash", "sleep 10"))
    await asyncio.sleep(1)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert vm.free.qsize() == vm.slots
    assert (await asyncio.gather(*[vm.run("bash", "echo 1") for _ in range(4)]))[3].stdout == "1\n"
