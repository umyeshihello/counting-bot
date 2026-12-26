#!/usr/bin/python3 -IS
"""PID 1 inside the microVM: accept one job over vsock, run it unprivileged, report back.

The host snapshots the VM while it waits in accept(). Every job runs in a fresh restore.
"""
import contextlib
import ctypes
import fcntl
import json
import os
import resource
import selectors
import signal
import socket
import struct
import subprocess
import time
from typing import TypedDict

HOST_CID, PORT, READY_PORT = 2, 5000, 5001
CAP = {"stdout": 4000, "stderr": 2000}
UID = 1000
LANGS = {"python": ("python3", "py"), "bash": ("bash", "sh"), "node": ("node", "js")}  # interpreter, file extension


class Job(TypedDict):
    lang: str
    code: str
    timeout: float
    now: float
    seed: str


libc = ctypes.CDLL(None, use_errno=True)


def mount(kind: str, target: str, opts: str = "") -> None:
    os.makedirs(target, exist_ok=True)
    if libc.mount(kind.encode(), target.encode(), kind.encode(), 0, opts.encode()) != 0:
        err = ctypes.get_errno()
        if err != 16:  # EBUSY: the kernel already mounted it (devtmpfs)
            raise OSError(err, f"mount {target}")


def limits() -> None:
    resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(job: Job) -> dict[str, object]:
    interpreter, extension = LANGS[job["lang"]]
    path = f"/tmp/main.{extension}"
    with open(path, "w") as f:
        f.write(job["code"])
    os.chmod(path, 0o644)
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/tmp",
           "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "USER": "counter"}
    end = time.monotonic() + job["timeout"]
    p = subprocess.Popen([interpreter, path], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, cwd="/tmp", env=env, user=UID, group=UID,
                         extra_groups=[], preexec_fn=limits)
    assert p.stdout and p.stderr
    out = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = timed_out = killed = False
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ, "stdout")
    sel.register(p.stderr, selectors.EVENT_READ, "stderr")
    while sel.get_map():
        if not killed:
            timed_out = p.poll() is None and time.monotonic() >= end
            if timed_out or p.returncode is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(-1, signal.SIGKILL)  # as PID 1: everything except us
                killed = True
        for key, _ in sel.select(0.02):
            data = os.read(key.fd, 65536)
            if not data:
                sel.unregister(key.fileobj)
                continue
            buf = out[key.data]
            room = CAP[key.data] - len(buf)
            truncated |= len(data) > room
            buf += data[:max(room, 0)]
    # A process may close both pipes and keep running.
    try:
        p.wait(max(0, end - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
        p.kill()
        p.wait()
    return {"exit": p.returncode, "timed_out": timed_out, "truncated": truncated,
            **{k: v.decode("utf-8", "replace") for k, v in out.items()}}


def unclone(job: Job) -> None:
    """Restores share clock and RNG state with the snapshot, so replace both."""
    time.clock_settime(time.CLOCK_REALTIME, job["now"])
    seed = bytes.fromhex(job["seed"])
    with open("/dev/urandom", "wb") as f:
        fcntl.ioctl(f, 0x40085203, struct.pack("ii", len(seed) * 8, len(seed)) + seed)  # RNDADDENTROPY
        fcntl.ioctl(f, 0x5207)  # RNDRESEEDCRNG


def main() -> None:
    mount("proc", "/proc")
    mount("sysfs", "/sys")
    mount("devtmpfs", "/dev")
    mount("tmpfs", "/tmp", "mode=1777,size=200m")
    mount("tmpfs", "/dev/shm", "mode=1777,size=64m")
    for name, target in (("fd", "fd"), ("stdin", "fd/0"), ("stdout", "fd/1"), ("stderr", "fd/2")):
        if not os.path.lexists(f"/dev/{name}"):
            os.symlink(f"/proc/self/{target}", f"/dev/{name}")
    with open("/proc/sys/net/ipv4/ping_group_range", "w") as f:
        f.write("0 2147483647")
    # Pull the interpreters into the page cache so restored VMs start them quickly.
    subprocess.run(["python3", "-c", "import json, math, random, re, sys"], check=True)
    subprocess.run(["bash", "-c", "seq 1 | cat; echo 1+1 | bc"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["node", "-e", "console.log(1)"], check=True, stdout=subprocess.DEVNULL)
    listener = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    listener.bind((socket.VMADDR_CID_ANY, PORT))
    listener.listen(1)
    with socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as ready:
        ready.connect((HOST_CID, READY_PORT))
    s, _ = listener.accept()  # <- snapshot point
    listener.close()
    job: Job = json.loads(s.makefile("rb").readline())
    unclone(job)
    s.sendall(json.dumps(run(job)).encode() + b"\n")
    while True:  # PID 1 must not exit; the host destroys the VM now
        time.sleep(60)


main()
