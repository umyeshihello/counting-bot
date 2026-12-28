"""Run untrusted code in a throwaway Firecracker microVM. There is no non-VM fallback.

Each slot has a snapshot of a clean booted VM. Every run restores it, uses it once and kills it.
"""
import asyncio
import contextlib
import fcntl
import json
import os
import re
import shutil
import sys
import time
from asyncio.subprocess import DEVNULL, Process
from dataclasses import dataclass
from pathlib import Path

VM = Path(__file__).resolve().parent / "vm"
RUN = VM / "run"
VCPUS, MEM_MIB, TIMEOUT = 1, 500, 15
START_TIMEOUT = 5
SLOTS = 2  # concurrent VMs; network.sh creates one tap device per slot
MAX_WAITING = 20
PORT, READY_PORT = 5000, 5001


class SandboxError(Exception):
    """The VM itself failed or was unavailable: not the fault of the code."""


@dataclass
class Result:
    stdout: str
    stderr: str
    exit: int
    timed_out: bool
    truncated: bool
    boot_ms: int = 0
    run_ms: int = 0


def vm_config(slot: int, sock: str) -> dict[str, object]:
    net = f"10.201.{slot}"
    args = ("ro quiet loglevel=0 reboot=k panic=-1 nomodule random.trust_cpu=on 8250.nr_uarts=0 "
            "i8042.noaux i8042.nomux i8042.nopnp i8042.dumbkbd ipv6.disable=1 "
            f"ip={net}.2::{net}.1:255.255.255.252::eth0:off init=/agent")

    def bucket(size: int) -> dict[str, object]:
        return {"bandwidth": {"size": size, "refill_time": 1000}}

    return {
        "boot-source": {"kernel_image_path": str(VM / "vmlinux"), "boot_args": args},
        "drives": [{"drive_id": "rootfs", "path_on_host": str(VM / "rootfs.ext4"),
                    "is_root_device": True, "is_read_only": True}],
        "machine-config": {"vcpu_count": VCPUS, "mem_size_mib": MEM_MIB},
        "network-interfaces": [{"iface_id": "eth0", "host_dev_name": f"cbtap{slot}",
                                "guest_mac": f"06:00:0a:c9:{slot:02x}:02",
                                "rx_rate_limiter": bucket(12_500_000),   # 100 Mbit/s down
                                "tx_rate_limiter": bucket(2_500_000)}],  # 20 Mbit/s up
        "vsock": {"guest_cid": 3, "uds_path": sock},
    }


async def api(sock: str, method: str, path: str, body: dict[str, object]) -> None:
    """One request to Firecracker's HTTP API."""
    reader, writer = await asyncio.open_unix_connection(sock)
    try:
        data = json.dumps(body).encode()
        writer.write(f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                     f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        await writer.drain()
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        if head.split()[1] != "204":
            size = re.search(r"content-length: (\d+)", head, re.I)
            raise SandboxError(f"{path}: {(await reader.readexactly(int(size[1]))).decode() if size else head}")
    finally:
        writer.close()


async def until(path: Path, proc: Process) -> None:
    """Wait for a socket that Firecracker creates."""
    while not path.exists():
        if proc.returncode is not None:
            raise SandboxError("Firecracker exited: " + (path.parent / "log").read_text(errors="replace")[-600:])
        await asyncio.sleep(0.002)


class Sandbox:
    def __init__(self, slots: int = SLOTS) -> None:
        self.slots = slots
        self.free: asyncio.Queue[int] = asyncio.Queue()
        self.waiting = self.total = 0

    async def start(self) -> None:
        """Boot one clean VM per slot and snapshot it. Must succeed before run()."""
        RUN.mkdir(exist_ok=True)
        self.lock = open(RUN / "lock", "w")  # noqa: SIM115 (held for the life of the process)
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SandboxError("another process is already using the VM slots") from None
        for slot in range(self.slots):
            await asyncio.wait_for(self._snapshot(slot), 30)
            self.free.put_nowait(slot)

    async def _launch(self, d: Path, *args: str) -> Process:
        for name in ("api", "v"):
            (d / name).unlink(missing_ok=True)
        with open(d / "log", "wb") as log:
            return await asyncio.create_subprocess_exec(
                str(VM / "firecracker"), "--api-sock", str(d / "api"), *args,
                stdin=DEVNULL, stdout=log, stderr=log, env={}, cwd=d)

    @staticmethod
    async def _destroy(proc: Process | None) -> None:
        if proc and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()

    async def _snapshot(self, slot: int) -> None:
        d = RUN / str(slot)
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(mode=0o700)
        (d / "vm.json").write_text(json.dumps(vm_config(slot, str(d / "v"))))
        ready = asyncio.Event()

        async def on_ready(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.read()  # until the agent has closed its side
            writer.close()
            ready.set()

        # Firecracker maps guest-initiated port N to <uds>_N on the host.
        server = await asyncio.start_unix_server(on_ready, d / f"v_{READY_PORT}")
        proc: Process | None = None
        try:
            proc = await self._launch(d, "--config-file", str(d / "vm.json"))
            try:
                await asyncio.wait_for(ready.wait(), 20)
            except TimeoutError:
                raise SandboxError("VM did not boot: " + (d / "log").read_text(errors="replace")[-600:]) from None
            await asyncio.sleep(0.2)  # let the agent settle in accept()
            await api(str(d / "api"), "PATCH", "/vm", {"state": "Paused"})
            await api(str(d / "api"), "PUT", "/snapshot/create",
                      {"snapshot_type": "Full", "snapshot_path": str(d / "state"), "mem_file_path": str(d / "mem")})
        finally:
            await self._destroy(proc)
            server.close()
            (d / f"v_{READY_PORT}").unlink(missing_ok=True)

    async def run(self, lang: str, code: str) -> Result:
        if lang not in ("python", "bash", "node"):
            raise ValueError(lang)
        if self.waiting >= MAX_WAITING:
            raise SandboxError("too many programs are queued")
        self.waiting += 1
        try:
            slot = await self.free.get()
        finally:
            self.waiting -= 1
        try:
            result = await self._run(RUN / str(slot), lang, code)
            self.total += 1
            return result
        except (OSError, EOFError, ValueError, KeyError, TypeError) as e:
            raise SandboxError(f"VM failure: {type(e).__name__}: {e}") from e
        finally:
            self.free.put_nowait(slot)

    async def _restore(self, d: Path, proc: Process) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        await until(d / "api", proc)
        # The memory file is mapped privately: a VM's writes never reach the snapshot.
        await api(str(d / "api"), "PUT", "/snapshot/load",
                  {"snapshot_path": str(d / "state"), "resume_vm": True,
                   "mem_backend": {"backend_type": "File", "backend_path": str(d / "mem")}})
        reader, writer = await asyncio.open_unix_connection(d / "v", limit=200_000)
        writer.write(f"CONNECT {PORT}\n".encode())
        if not (await reader.readline()).startswith(b"OK "):
            writer.close()
            raise SandboxError("the VM agent did not answer")
        return reader, writer

    async def _run(self, d: Path, lang: str, code: str) -> Result:
        proc: Process | None = None
        writer: asyncio.StreamWriter | None = None
        t0 = time.monotonic()
        try:
            proc = await self._launch(d)
            reader, writer = await asyncio.wait_for(self._restore(d, proc), START_TIMEOUT)
            t1 = time.monotonic()
            job = {"lang": lang, "code": code, "timeout": TIMEOUT, "now": time.time(), "seed": os.urandom(32).hex()}
            writer.write(json.dumps(job).encode() + b"\n")
            await asyncio.wait_for(writer.drain(), START_TIMEOUT)  # the code can be several megabytes
            raw: bytes | None
            try:
                raw = await asyncio.wait_for(reader.readline(), TIMEOUT + 1)
            except TimeoutError:  # guest too wedged to report its own timeout
                raw = None
            except ConnectionResetError:
                raw = b""
            t2 = time.monotonic()
            if raw is None:
                r = Result("", "", -9, True, False)
            elif not raw.endswith(b"\n"):  # e.g. the guest kernel died under the code
                r = Result("", "the VM crashed", -1, False, False)
            else:
                j = json.loads(raw)
                r = Result(str(j["stdout"])[:4000], str(j["stderr"])[:2000], int(j["exit"]),
                           bool(j["timed_out"]), bool(j["truncated"]))
            r.boot_ms, r.run_ms = int((t1 - t0) * 1000), int((t2 - t1) * 1000)
            return r
        finally:
            if writer:
                writer.close()
            await self._destroy(proc)


async def cli(lang: str, code: str) -> None:
    s = Sandbox(1)
    await s.start()
    print(await s.run(lang, code))


if __name__ == "__main__":  # python sandbox.py python 'print(1)'
    asyncio.run(cli(*sys.argv[1:]))
