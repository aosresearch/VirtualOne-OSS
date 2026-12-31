#!/usr/bin/env python3
"""One-shot zero-cold-boot-prop hostlinkd bootstrapper for dm2q-emu.

`--backend hvf` (macOS) keeps its files in `run-macos/`. `--backend x86-jit` runs inside the Linux container,
keeps them in `/data/ready`, and stores the phone's disk as layers of changed blocks over the read-only stock image.

Produces a clean, ready-to-launch golden snapshot (`run-macos/<fw>-ready.snap`)
and matching private HLDK lease (`run-macos/<fw>-ready.snap.lease`) without
modifying stock system, vendor, boot, or vbmeta partitions:

  Phase 1 (temporary headless staging boot, --adb --lock-state unlocked):
    - Pulls stock `/vendor/etc/selinux/precompiled_sepolicy` and builds the
      in-RAM augmented policy (`run-macos/<fw>-hostlink-sepolicy`) adding only
      the scoped `hl_guest_worker` domain under Enforcing SELinux.
    - Stages `/data/local/tmp/hostlinkd-dm2q-guest` (0755).
    - Stages temporary `/data/misc/adb/adb_keys` + temporary USB ADB setting for
      Phase 2 handoff, marks Setup Wizard complete (unless --keep-setup-wizard),
      and cleanly powers off.

  Phase 2 (100% clean headless cold boot, ZERO --adb, --lock-state locked):
    - Boots stock firmware locked (`verifiedbootstate=green`, `ro.debuggable=0`,
      `ro.adb.secure=1`, zero `/adb_debug.prop` or `/force_debuggable`) with
      `--hostlinkd-socket` + `--sepolicy-ram` + `--sepolicy-profile`.
    - Launches `hostlinkd-dm2q-guest` with an ephemeral 0600 HLDK lease
      (`--unlink-lease`) and elevates ONLY that PID via `elevate-pid` over the
      emulator control socket into `u:r:hl_guest_worker:s0`.
    - Waits for `hostlinkd-dm2q` authenticated probe readiness, disconnects USB
      ADB, and scrubs ALL Phase 2 ADB traces over `hostlinkd` itself
      (`/data/misc/adb/adb_keys` removed, `adb_enabled=0`,
      `development_settings_enabled=0`, `persist.sys.usb.config=mtp,conn_gadget`,
      `ctl.stop adbd`).
    - Verifies clean invariants and saves `run-macos/<fw>-ready.snap` +
      `run-macos/<fw>-ready.snap.lease`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Optional

BOOT_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
REMOTE_BIN = "/data/local/tmp/hostlinkd-dm2q-guest"
REMOTE_LEASE = "/data/local/tmp/.hl-lease"
REMOTE_LOG = "/data/local/tmp/.hl-guest.log"
DEFAULT_SERIAL_DEV = "/dev/ttyHS2"
DEFAULT_USB_ADB = "127.0.0.1:5555"
DEFAULT_HOSTLINKD_ADDR = "127.0.0.1:15555"
DEFAULT_USB_CONFIG = "mtp,conn_gadget"
DEFAULT_WIFI_SSID = "HomeWiFi"
ADBD_QUIET_SECONDS = 15.0
QUIET_IDLE_SHARE = 0.5
QUIET_TIMEOUT_SECONDS = 600.0
SETUP_WIZARD = "com.sec.android.app.SecSetupWizard"
TOOLS = Path(__file__).resolve().parent
GUEST_CORES = 8  # a snapshot only loads with the number of cores it was saved with
SNAPSHOT_FREE_BYTES = 30 << 30  # guest RAM, two copies of the changed blocks, and room for the first boot
SIDECAR_SUFFIXES = (".k250a", ".hwvault", ".efs-overlay")


TIMEOUT_SCALE = 1.0  # how much slower than Hypervisor.framework the guest is


@dataclass
class Backend:
    """What differs between macOS and the Linux container."""

    name: str
    log_name: str  # the prefix of the backend's own log lines
    run_dir: Path
    emulator: Path
    host_bin: Path
    guest_bin: Path
    layered: bool  # the disk holds changed blocks over the firmware's image; otherwise it is an APFS clone
    timeout_scale: float
    boot_timeout: float
    env: dict[str, str] = field(default_factory=dict)

    def environment(self) -> dict[str, str]:
        env = os.environ.copy()
        for key, value in self.env.items():
            env.setdefault(key, value)
        return env

    def new_disk(self, fw_dir: Path, disk: Path) -> None:
        for path in (disk, *sidecars(disk)):
            path.unlink(missing_ok=True)
        if not self.layered:  # the emulator makes an empty layer by itself
            apfs_clone(fw_dir / "disk.img", disk)

    def command(self, fw_dir: Path, kernel: Path, disk: Path, keybox: Path, offsets: Path, ctl_sock: Path) -> list[str]:
        return [
            str(self.emulator),
            "--backend", self.name,
            "--display", "headless",
            "--samsung-rkp",
            "--arm32",
            "--cores", str(GUEST_CORES),
            "--kernel", str(kernel),
            "--dtb", str(fw_dir / "dtb-dm2q.dtb"),
            "--initrd", str(fw_dir / "ramdisk.cpio"),
            *(["--disk-base", str(fw_dir / "disk.img")] if self.layered else []),
            "--disk", str(disk),
            "--keybox", str(keybox),
            "--append", (fw_dir / "cmdline").read_text(encoding="utf-8").strip(),
            "--no-emulator-announce",
            "--sepolicy-profile", str(offsets),
            "--control-socket", str(ctl_sock),
        ]


def make_backend(name: str, repo: Path, run_dir: Optional[str]) -> Backend:
    if name == "hvf":
        return Backend(
            name="hvf",
            log_name="hvf",
            run_dir=Path(run_dir) if run_dir else repo / "run-macos",
            emulator=repo / "build-macos/dm2q-emu",
            host_bin=repo / "tools/hostlinkd/bin/hostlinkd-dm2q",
            guest_bin=repo / "tools/hostlinkd/bin/hostlinkd-dm2q-guest",
            layered=False,
            timeout_scale=1.0,
            boot_timeout=240.0,
            env={"DM2Q_GPU_BACKEND": "metal"},
        )
    data = Path(os.environ.get("DATA_DIR", "/data"))
    return Backend(
        name="x86-jit",
        log_name="x86-jit",
        run_dir=Path(run_dir) if run_dir else data / "ready",
        emulator=Path(shutil.which("dm2q-emu") or "/usr/local/bin/dm2q-emu"),
        host_bin=Path(shutil.which("hostlinkd-dm2q") or "/usr/local/bin/hostlinkd-dm2q"),
        guest_bin=Path("/opt/dm2q/hostlinkd/hostlinkd-dm2q-guest"),
        layered=True,
        timeout_scale=8.0,
        boot_timeout=3600.0,
        env={
            "XDG_CACHE_HOME": str(data / "cache"),
            "DM2Q_SPIRV_CACHE_DIR": str(data / "cache/shaders"),
            "DM2Q_SLOT": "docker",
        },
    )


def scaled(seconds: float) -> float:
    return seconds * TIMEOUT_SCALE


def sidecars(disk: Path) -> list[Path]:
    return [Path(str(disk) + suffix) for suffix in SIDECAR_SUFFIXES]


def log(msg: str) -> None:
    print(f"[setup-hostlinkd] {msg}", flush=True)


def find_adb() -> str:
    env_adb = os.environ.get("DM2Q_ADB")
    if env_adb and os.access(env_adb, os.X_OK):
        return env_adb
    candidates = [
        shutil.which("adb"),
        "/opt/homebrew/bin/adb",
        "/usr/local/bin/adb",
        os.path.join(os.environ.get("ANDROID_HOME", ""), "platform-tools", "adb"),
        os.path.expanduser("~/Library/Android/sdk/platform-tools/adb"),
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise RuntimeError("adb not found; install android-platform-tools or set DM2Q_ADB")


def adb_env() -> dict[str, str]:
    env = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        "LC_ALL": "C",
        "ADB_LOCAL_TRANSPORT_MAX_PORT": "0",
        "ADB_MDNS": "0",
        "ADB_LIBUSB": "0",
    }
    for name in ("HOME", "ANDROID_ADB_SERVER_PORT", "TMPDIR"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def ensure_adb_keypair(adb_bin: str) -> Path:
    android_dir = Path.home() / ".android"
    priv = android_dir / "adbkey"
    pub = android_dir / "adbkey.pub"
    if not pub.is_file():
        android_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        subprocess.run([adb_bin, "keygen", str(priv)], env=adb_env(), check=True, capture_output=True)
    if not pub.is_file():
        raise RuntimeError(f"failed to generate host ADB public key at {pub}")
    return pub


def run_adb(
    adb_bin: str,
    serial: str,
    args: list[str],
    timeout: float = 30.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        [adb_bin, "-s", serial, *args],
        env=adb_env(),
        text=True,
        capture_output=True,
        timeout=scaled(timeout),
        check=False,
    )
    if check and res.returncode != 0:
        raise RuntimeError(
            f"adb -s {serial} {' '.join(args)} failed (rc={res.returncode}): "
            f"stdout={res.stdout.strip()!r} stderr={res.stderr.strip()!r}"
        )
    return res


def try_adb_shell(adb_bin: str, serial: str, cmd: str, timeout: float = 8.0) -> Optional[str]:
    try:
        subprocess.run(
            [adb_bin, "connect", serial],
            env=adb_env(),
            capture_output=True,
            text=True,
            timeout=scaled(5.0),
            check=False,
        )
        res = run_adb(adb_bin, serial, ["shell", cmd], timeout=timeout, check=False)
        if res.returncode == 0:
            return res.stdout.strip()
        if "offline" in res.stderr:  # adb keeps a connection that it made before adbd was up
            subprocess.run([adb_bin, "disconnect", serial], env=adb_env(), capture_output=True, timeout=scaled(5.0), check=False)
    except (subprocess.TimeoutExpired, OSError):
        pass
    return None


def wait_adb_ready(adb_bin: str, serial: str, timeout: float = 180.0, proc: Optional[subprocess.Popen] = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"emulator exited early (code {proc.returncode}) while waiting for ADB on {serial}")
        if try_adb_shell(adb_bin, serial, "echo ok", timeout=5.0) == "ok":
            return
        time.sleep(1.5)
    raise RuntimeError(f"timed out after {timeout:.0f}s waiting for ADB on {serial}")


def wait_boot_completed(
    adb_bin: str,
    serial: str,
    timeout: float = 240.0,
    proc: Optional[subprocess.Popen] = None,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"emulator exited early (code {proc.returncode}) while waiting for boot_completed")
        out = try_adb_shell(adb_bin, serial, "getprop sys.boot_completed", timeout=6.0)
        if out == "1":
            return
        time.sleep(2.0)
    raise RuntimeError(f"timed out after {timeout:.0f}s waiting for sys.boot_completed=1 on {serial}")


def send_ctl(ctl_socket: Path, command: str, timeout: float = 15.0) -> str:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(scaled(timeout))
    try:
        sock.connect(str(ctl_socket))
        sock.sendall((command + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            text = b"".join(chunks).decode("utf-8", errors="replace")
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if lines and (lines[-1] == "ok" or lines[-1].startswith("error:")):
                if lines[-1].startswith("error:"):
                    raise RuntimeError(f"control command {command!r} failed: {lines[-1]}")
                return "\n".join(lines[:-1])
        raise RuntimeError(f"control socket closed without reply for {command!r}")
    finally:
        sock.close()


def wait_ctl_ready(ctl_socket: Path, timeout: float = 30.0, proc: Optional[subprocess.Popen] = None) -> None:
    timeout = scaled(timeout)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"emulator exited early (code {proc.returncode}) before control socket appeared")
        if ctl_socket.exists():
            try:
                send_ctl(ctl_socket, "ping", timeout=2.0)
                return
            except (OSError, RuntimeError):
                pass
        time.sleep(0.25)
    raise RuntimeError(f"timed out waiting for control socket {ctl_socket}")


def wait_probe_ready(probe_socket: Path, timeout: float = 60.0) -> str:
    timeout = scaled(timeout)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if probe_socket.exists():
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(3.0)
            try:
                sock.connect(str(probe_socket))
                data = sock.recv(128).decode("ascii", errors="ignore").strip()
                if BOOT_ID_RE.match(data):
                    return data
            except OSError:
                pass
            finally:
                sock.close()
        time.sleep(0.5)
    raise RuntimeError(f"timed out after {timeout:.0f}s waiting for hostlinkd probe {probe_socket}")


def write_console_fifo(fifo_path: Path, cmd: str) -> None:
    fd = os.open(str(fifo_path), os.O_WRONLY | os.O_NONBLOCK)
    try:
        payload = (cmd + "\n").encode("utf-8")
        view = memoryview(payload)
        off = 0
        deadline = time.monotonic() + scaled(5.0)
        while off < len(payload):
            try:
                off += os.write(fd, view[off:])
            except BlockingIOError:
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)
    finally:
        os.close(fd)


def run_console_marker(
    fifo_path: Path,
    log_path: Path,
    shell_cmd: str,
    marker: str,
    timeout: float = 30.0,
    proc: Optional[subprocess.Popen] = None,
) -> bool:
    offset = log_path.stat().st_size if log_path.exists() else 0
    write_console_fifo(fifo_path, f"{shell_cmd}; echo {marker}")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        if log_path.exists():
            with log_path.open("r", encoding="utf-8", errors="ignore") as f:
                f.seek(offset)
                if marker in f.read():
                    return True
        time.sleep(0.3)
    return False


def stop_process(proc: Optional[subprocess.Popen], name: str, grace: float = 15.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    grace = scaled(grace)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    log(f"forcing stop of {name} (pid={proc.pid})")
    try:
        proc.kill()
        proc.wait(timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def apfs_clone(src: Path, dst: Path) -> None:
    tmp = dst.parent / f".{dst.name}.clone.{os.getpid()}"
    try:
        if tmp.exists():
            tmp.unlink()
        subprocess.run(["cp", "-c", str(src), str(tmp)], check=True)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def firmware_identity(fw_dir: Path) -> dict[str, object]:
    """What a layered snapshot depends on: it holds only the blocks that differ from this disk."""
    disk = (fw_dir / "disk.img").stat()
    return {"diskBytes": disk.st_size, "diskModifiedNs": disk.st_mtime_ns, "imageSha256": sha256_file(fw_dir / "Image")}


def wait_until_quiet(adb_bin: str, serial: str, timeout: float) -> str:
    """Let the work after a first boot (app updates, indexing) finish. What is still running would go on after every restore."""
    deadline = time.monotonic() + timeout
    before: Optional[list[int]] = None
    quiet = 0
    idle = 0.0
    while time.monotonic() < deadline:
        res = run_adb(adb_bin, serial, ["shell", "head -n 1 /proc/stat"], timeout=15.0, check=False)
        now = [int(field) for field in res.stdout.split()[1:9]]
        if before and len(now) == len(before) and sum(now) > sum(before):
            idle = (now[3] + now[4] - before[3] - before[4]) / (sum(now) - sum(before))
            quiet = quiet + 1 if idle >= QUIET_IDLE_SHARE else 0
            if quiet == 3:
                return f"quiet ({idle:.0%} idle)"
        before = now or before
        time.sleep(10.0)
    return f"still busy after {timeout:.0f} s ({idle:.0%} idle); going on"


def wait_home_focused(adb_bin: str, serial: str, timeout: float = 30.0) -> str:
    """The snapshot shows whatever is on the screen, so wait for the launcher rather than for a fixed time."""
    deadline = time.monotonic() + scaled(timeout)
    focus = ""
    while time.monotonic() < deadline:
        res = run_adb(
            adb_bin,
            serial,
            ["shell", "dumpsys power | grep -m1 mWakefulness=; dumpsys window | grep -m1 mCurrentFocus="],
            timeout=15.0,
            check=False,
        )
        focus = " ".join(res.stdout.split())
        if "mWakefulness=Awake" in focus and "launcher" in focus.lower():
            return focus
        run_adb(
            adb_bin,
            serial,
            ["shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; cmd activity start-activity -a android.intent.action.MAIN -c android.intent.category.HOME"],
            timeout=15.0,
            check=False,
        )
        time.sleep(scaled(1.0))
    raise RuntimeError(f"the home screen did not come up; focus: {focus!r}")


def verify_hostlinkd_invariants(adb_bin: str, hostlinkd_serial: str) -> dict[str, str]:
    probe_cmd = (
        "echo adbd=$(getprop init.svc.adbd); "
        "echo adb_enabled=$(cmd settings get global adb_enabled); "
        "echo dev_settings=$(cmd settings get global development_settings_enabled); "
        "echo non_market=$(cmd settings get global install_non_market_apps); "
        "echo non_market_secure=$(cmd settings get secure install_non_market_apps); "
        "echo usb_config=$(getprop sys.usb.config); "
        "echo persist_usb_config=$(getprop persist.sys.usb.config); "
        "echo selinux=$(getenforce); "
        "echo vbmeta_state=$(getprop ro.boot.vbmeta.device_state); "
        "echo verifiedboot=$(getprop ro.boot.verifiedbootstate); "
        "echo debuggable=$(getprop ro.debuggable); "
        "echo adb_secure=$(getprop ro.adb.secure); "
        "echo user0=$(cmd activity get-started-user-state 0); "
        "echo provisioned=$(cmd settings get global device_provisioned); "
        "echo adb_debug_prop=$(test -e /adb_debug.prop && echo present || echo absent); "
        "echo force_debuggable=$(test -e /force_debuggable && echo present || echo absent); "
        "echo root_adb_keys=$(test -e /adb_keys && echo present || echo absent); "
        "echo data_adb_keys=$(test -e /data/misc/adb/adb_keys && echo present || echo absent); "
        "echo lease_file=$(test -e /data/local/tmp/.hl-lease && echo present || echo absent); "
        "echo wifi_ip=$(ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | head -n 1); "
        "echo hl_ctx=$(ps -AZ | grep hostlinkd-dm2q | head -n 1)"
    )
    res = run_adb(adb_bin, hostlinkd_serial, ["shell", probe_cmd], timeout=20.0, check=True)
    info: dict[str, str] = {}
    for line in res.stdout.splitlines():
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            info[k] = v.strip()
    return info


def keep_adbd_stopped(adb_bin: str, hostlinkd_serial: str, timeout: float = 120.0) -> None:
    """Keep adbd stopped until user 0 is unlocked and adbd stays stopped for 15s."""
    timeout = scaled(timeout)
    deadline = time.monotonic() + timeout
    quiet_since: Optional[float] = None
    while quiet_since is None or (time.monotonic() - quiet_since) < ADBD_QUIET_SECONDS:
        if time.monotonic() > deadline:
            raise RuntimeError(f"adbd did not stay stopped within {timeout:.0f}s")
        res = run_adb(
            adb_bin,
            hostlinkd_serial,
            [
                "shell",
                "echo $(getprop init.svc.adbd) $(cmd settings get global adb_enabled) "
                "$(cmd activity get-started-user-state 0)",
            ],
            timeout=15.0,
            check=False,
        )
        parts = res.stdout.split()
        if parts == ["stopped", "0", "RUNNING_UNLOCKED"]:
            quiet_since = quiet_since or time.monotonic()
        else:
            quiet_since = None
        if parts[:2] != ["stopped", "0"]:
            run_adb(
                adb_bin,
                hostlinkd_serial,
                [
                    "shell",
                    f"cmd settings put global adb_enabled 0; "
                    f"cmd settings put global development_settings_enabled 0; "
                    f"setprop persist.sys.usb.config {DEFAULT_USB_CONFIG}; "
                    f"setprop sys.usb.config {DEFAULT_USB_CONFIG}; "
                    f"setprop ctl.stop adbd",
                ],
                timeout=15.0,
                check=False,
            )
        time.sleep(1.0)


def ensure_wifi_connected(adb_bin: str, hostlinkd_serial: str, ssid: str = DEFAULT_WIFI_SSID, timeout: float = 45.0) -> str:
    """Enable Wi-Fi, connect to the emulated AP, and wait for an IPv4 lease on wlan0."""
    run_adb(adb_bin, hostlinkd_serial, ["shell", "cmd wifi set-wifi-enabled enabled"], timeout=15.0, check=False)
    timeout = scaled(timeout)
    deadline = time.monotonic() + timeout
    connect_sent = 0.0
    while time.monotonic() < deadline:
        ip_res = run_adb(
            adb_bin,
            hostlinkd_serial,
            ["shell", "ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | head -n 1"],
            timeout=10.0,
            check=False,
        )
        addr = ip_res.stdout.strip()
        if addr and "." in addr:
            return addr
        now = time.monotonic()
        if now - connect_sent >= 5.0:
            run_adb(
                adb_bin,
                hostlinkd_serial,
                ["shell", f"cmd wifi start-scan; cmd wifi connect-network {ssid} open"],
                timeout=15.0,
                check=False,
            )
            connect_sent = now
        time.sleep(1.5)
    raise RuntimeError(f"Wi-Fi did not obtain an IPv4 address on {ssid!r} within {timeout:.0f}s")


def dump_live_sepolicy(
    b: Backend,
    fw_dir: Path,
    fw_name: str,
    kernel_path: Path,
    keybox_path: Path,
    offsets_path: Path,
    stock_sepolicy_path: Path,
    hostlink_sepolicy_path: Path,
) -> None:
    dump_log = b.run_dir / f"{fw_name}-bootstrap-dump.log"
    ctl_sock = b.run_dir / f"{fw_name}-dump.sock"
    dump_disk = b.run_dir / f"{fw_name}-dump-disk.img"
    for p in (ctl_sock, stock_sepolicy_path):
        p.unlink(missing_ok=True)
    b.new_disk(fw_dir, dump_disk)

    cmd = b.command(fw_dir, kernel_path, dump_disk, keybox_path, offsets_path, ctl_sock)
    cmd += ["--sepolicy-dump", str(stock_sepolicy_path)]
    env = b.environment()

    log("Step 0/2: dumping exact live binary SELinux policy from early init")
    log_fh = dump_log.open("wb")
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        wait_ctl_ready(ctl_sock, timeout=30.0, proc=proc)
        deadline = time.monotonic() + scaled(60.0)
        status = ""
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Step 0 dump emulator exited early (code {proc.returncode}); see {dump_log}")
            status = send_ctl(ctl_sock, "sepolicy-ram status", timeout=5.0)
            if "dumped=1" in status and stock_sepolicy_path.is_file() and stock_sepolicy_path.stat().st_size > 0:
                break
            time.sleep(0.25)
        if "dumped=1" not in status or not stock_sepolicy_path.is_file():
            raise RuntimeError(f"Step 0 timed out dumping live SELinux policy (status={status!r}); see {dump_log}")
        log(f"Step 0: captured live binary SELinux policy ({stock_sepolicy_path.stat().st_size} bytes)")
    finally:
        stop_process(proc, "step0 dump dm2q-emu", grace=10.0)
        log_fh.close()
        for p in (ctl_sock, dump_disk, *(Path(str(dump_disk) + s) for s in SIDECAR_SUFFIXES)):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "build-hostlink-sepolicy.py"),
            "--in", str(stock_sepolicy_path),
            "--out", str(hostlink_sepolicy_path),
        ],
        check=True,
    )


def phase1_stage(
    b: Backend,
    fw_dir: Path,
    fw_name: str,
    kernel_path: Path,
    disk_path: Path,
    keybox_path: Path,
    offsets_path: Path,
    hostlink_sepolicy_path: Path,
    adb_bin: str,
    adb_pub_path: Path,
    keep_setup_wizard: bool,
    boot_timeout: float,
) -> None:
    guest_bin = b.guest_bin
    phase1_log = b.run_dir / f"{fw_name}-bootstrap-phase1.log"
    ctl_sock = b.run_dir / f"{fw_name}-phase1.sock"
    ctl_sock.unlink(missing_ok=True)

    cmd = b.command(fw_dir, kernel_path, disk_path, keybox_path, offsets_path, ctl_sock)
    cmd += ["--adb", "--lock-state", "unlocked", "--sepolicy-ram", str(hostlink_sepolicy_path)]
    env = b.environment()

    log(f"Phase 1/2: temporary headless staging boot (log: {phase1_log})")
    log_fh = phase1_log.open("wb")
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        wait_ctl_ready(ctl_sock, timeout=30.0, proc=proc)

        swap_deadline = time.monotonic() + scaled(90.0)
        swapped_status = ""
        while time.monotonic() < swap_deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Phase 1 emulator exited early (code {proc.returncode}); see {phase1_log}")
            swapped_status = send_ctl(ctl_sock, "sepolicy-ram status", timeout=5.0)
            if "swapped=1" in swapped_status:
                break
            time.sleep(0.5)
        if "swapped=1" not in swapped_status:
            raise RuntimeError(f"Phase 1: SePolicyRam did not swap policy within 90s (status: {swapped_status})")
        log(f"Phase 1: in-RAM SELinux policy swapped ({swapped_status})")

        # Wait until Android boots far enough for USB ADB and sys.boot_completed=1.
        deadline = time.monotonic() + boot_timeout
        adb_up = False
        boot_done = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Phase 1 emulator exited early (code {proc.returncode}); see {phase1_log}")

            if not adb_up:
                if try_adb_shell(adb_bin, DEFAULT_USB_ADB, "echo ok", timeout=4.0) == "ok":
                    adb_up = True
                    log("Phase 1: USB ADB connected on 127.0.0.1:5555")
            if adb_up:
                if try_adb_shell(adb_bin, DEFAULT_USB_ADB, "getprop sys.boot_completed", timeout=5.0) == "1":
                    boot_done = True
                    break
            time.sleep(2.0)

        if not adb_up:
            raise RuntimeError(f"Phase 1: USB ADB never came up within {boot_timeout:.0f}s; see {phase1_log}")
        if not boot_done:
            raise RuntimeError(f"Phase 1: sys.boot_completed=1 not reached within {boot_timeout:.0f}s; see {phase1_log}")

        log("Phase 1: Android boot completed; staging hostlinkd-dm2q-guest and temporary Phase-2 handoff")
        run_adb(adb_bin, DEFAULT_USB_ADB, ["push", str(guest_bin), REMOTE_BIN], timeout=60.0, check=True)
        run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", f"chmod 0755 {REMOTE_BIN}"], timeout=15.0, check=True)

        remote_pub = "/data/local/tmp/.hl-adbkey.pub"
        remote_stage_log = "/data/local/tmp/.hl-stage.log"
        run_adb(adb_bin, DEFAULT_USB_ADB, ["push", str(adb_pub_path), remote_pub], timeout=15.0, check=True)
        run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", f"chmod 0600 {remote_pub}"], timeout=10.0, check=True)

        # Prime kernel sidtab so elevate-pid resolves u:r:hl_guest_worker:s0.
        run_adb(
            adb_bin,
            DEFAULT_USB_ADB,
            ["shell", "echo -n 'u:r:hl_guest_worker:s0' > /sys/fs/selinux/context"],
            timeout=10.0,
            check=True,
        )

        # Launch one-shot hostlinkd-dm2q-guest --stage-adb-key and elevate it to install /data/misc/adb/adb_keys.
        stage_launch = (
            f"rm -f {remote_stage_log}; "
            f"trap '' HUP; {REMOTE_BIN} --stage-adb-key {remote_pub} --wait-elevate {scaled(30):.0f}s "
            f"</dev/null >{remote_stage_log} 2>&1 & echo $!"
        )
        res = run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", stage_launch], timeout=15.0, check=True)
        pid_text = res.stdout.strip().splitlines()[-1].strip()
        if not pid_text.isdigit():
            raise RuntimeError(f"Phase 1: failed to capture staging helper PID, got: {res.stdout!r}")
        stage_pid = int(pid_text)

        # Wait for execve of hostlinkd-dm2q-guest to complete before calling elevate-pid.
        wait_exec_deadline = time.monotonic() + scaled(10.0)
        while time.monotonic() < wait_exec_deadline:
            chk = run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", f"cat {remote_stage_log} 2>/dev/null || true"], timeout=5.0, check=False)
            if "HOSTLINKD_DM2Q_WAITING_ELEVATE" in chk.stdout:
                break
            time.sleep(0.15)

        elevated = send_ctl(ctl_sock, f"elevate-pid {stage_pid}", timeout=10.0)
        log(f"Phase 1: elevated staging helper pid={stage_pid} ({elevated})")

        stage_deadline = time.monotonic() + scaled(20.0)
        stage_ok = False
        last_stage_log = ""
        while time.monotonic() < stage_deadline:
            chk = run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", f"cat {remote_stage_log} 2>/dev/null || true"], timeout=8.0, check=False)
            last_stage_log = chk.stdout.strip()
            if "HOSTLINKD_DM2Q_STAGE_OK" in last_stage_log:
                stage_ok = True
                break
            time.sleep(0.3)
        if not stage_ok:
            raise RuntimeError(f"Phase 1: --stage-adb-key did not finish cleanly; log={last_stage_log!r}")
        log(f"Phase 1: staged /data/misc/adb/adb_keys ({last_stage_log.splitlines()[-1]})")

        # Configure temporary Phase-2 USB ADB handoff and mark Setup Wizard complete (shell has WRITE_SECURE_SETTINGS).
        setup_cmds = [f"rm -f {remote_stage_log}"]
        if not keep_setup_wizard:
            setup_cmds.extend([
                "cmd settings put global device_provisioned 1",
                "cmd settings put secure user_setup_complete 1",
            ])
        setup_cmds.extend([
            "cmd settings put global development_settings_enabled 1",
            "cmd settings put global adb_enabled 1",
            "sync",
            "sync",
        ])
        run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", " && ".join(setup_cmds)], timeout=20.0, check=True)

        # Disconnect host ADB and cleanly stop Phase 1 VM so /data flushes to disk.
        subprocess.run([adb_bin, "disconnect", DEFAULT_USB_ADB], env=adb_env(), capture_output=True, timeout=10.0, check=False)
        time.sleep(1.5)
        log("Phase 1: shutting down temporary staging VM cleanly")
        stop_process(proc, "phase1 dm2q-emu", grace=20.0)
    finally:
        stop_process(proc, "phase1 dm2q-emu", grace=10.0)
        log_fh.close()
        if ctl_sock.exists():
            try:
                ctl_sock.unlink()
            except OSError:
                pass


def phase2_clean_bake(
    b: Backend,
    fw_dir: Path,
    fw_name: str,
    kernel_path: Path,
    disk_path: Path,
    keybox_path: Path,
    offsets_path: Path,
    hostlink_sepolicy_path: Path,
    adb_bin: str,
    hostlinkd_addr: str,
    snap_path: Path,
    snap_lease_path: Path,
    keep_setup_wizard: bool,
    boot_timeout: float,
) -> dict[str, str]:
    run_dir = b.run_dir
    host_bin = b.host_bin
    link_dir = run_dir / "link"
    link_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(link_dir, 0o700)

    pipe_sock = link_dir / "pipe.sock"
    lease_path = link_dir / "lease"
    probe_sock = link_dir / "probe.sock"
    ctl_sock = run_dir / f"{fw_name}.sock"
    phase2_log = run_dir / f"{fw_name}-bootstrap-phase2.log"
    hl_log = run_dir / f"{fw_name}-bootstrap-hostlinkd.log"

    for p in (pipe_sock, lease_path, probe_sock, ctl_sock):
        if p.exists():
            p.unlink()

    # Generate fresh private 0600 182-byte HLDK lease using hostlinkd-dm2q itself.
    subprocess.run([str(host_bin), "new-lease", str(lease_path)], check=True)
    os.chmod(lease_path, 0o600)

    hl_cmd = [
        str(host_bin),
        "--listen", hostlinkd_addr,
        "--pipe-socket", str(pipe_sock),
        "--lease-file", str(lease_path),
        "--probe-listen", str(probe_sock),
    ]
    hl_log_fh = hl_log.open("wb")
    hl_proc: Optional[subprocess.Popen] = None

    emu_cmd = b.command(fw_dir, kernel_path, disk_path, keybox_path, offsets_path, ctl_sock)
    emu_cmd += ["--hostlinkd-socket", str(pipe_sock), "--sepolicy-ram", str(hostlink_sepolicy_path)]
    env = b.environment()
    emu_log_fh = phase2_log.open("wb")
    emu_proc: Optional[subprocess.Popen] = None

    try:
        log(f"Phase 2/2: starting hostlinkd-dm2q on {hostlinkd_addr}")
        hl_proc = subprocess.Popen(hl_cmd, stdout=hl_log_fh, stderr=subprocess.STDOUT)

        log(f"Phase 2/2: 100% clean cold boot (NO --adb, locked, log: {phase2_log})")
        emu_proc = subprocess.Popen(emu_cmd, stdout=emu_log_fh, stderr=subprocess.STDOUT, env=env)
        wait_ctl_ready(ctl_sock, timeout=30.0, proc=emu_proc)

        # Wait for in-RAM SELinux policy swap to complete early in init.
        swap_deadline = time.monotonic() + scaled(90.0)
        swapped_status = ""
        while time.monotonic() < swap_deadline:
            if emu_proc.poll() is not None:
                raise RuntimeError(f"Phase 2 emulator exited early (code {emu_proc.returncode}); see {phase2_log}")
            swapped_status = send_ctl(ctl_sock, "sepolicy-ram status", timeout=5.0)
            if "swapped=1" in swapped_status:
                break
            time.sleep(0.5)
        if "swapped=1" not in swapped_status:
            raise RuntimeError(f"Phase 2: SePolicyRam did not swap policy within 90s (status: {swapped_status})")
        log(f"Phase 2: in-RAM SELinux policy swapped ({swapped_status})")

        # Connect over stock USB ADB (uid=2000 shell, ro.debuggable=0) and wait for boot_completed.
        log("Phase 2: waiting for clean Android boot + temporary USB ADB handoff on 127.0.0.1:5555")
        wait_adb_ready(adb_bin, DEFAULT_USB_ADB, timeout=boot_timeout, proc=emu_proc)
        wait_boot_completed(adb_bin, DEFAULT_USB_ADB, timeout=boot_timeout, proc=emu_proc)

        # Stage ephemeral 0600 lease and launch hostlinkd-dm2q-guest as uid=2000.
        run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", "pkill -f hostlinkd-dm2q-guest || true"], timeout=10.0, check=False)
        run_adb(adb_bin, DEFAULT_USB_ADB, ["push", str(lease_path), REMOTE_LEASE], timeout=15.0, check=True)
        run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", f"chmod 0600 {REMOTE_LEASE}"], timeout=10.0, check=True)

        launch_cmd = (
            f"rm -f {REMOTE_LOG}; "
            f"trap '' HUP; {REMOTE_BIN} --device {DEFAULT_SERIAL_DEV} --lease-file {REMOTE_LEASE} --unlink-lease --wait-elevate {scaled(30):.0f}s "
            f"</dev/null >{REMOTE_LOG} 2>&1 & echo $!"
        )
        res = run_adb(adb_bin, DEFAULT_USB_ADB, ["shell", launch_cmd], timeout=15.0, check=True)
        pid_text = res.stdout.strip().splitlines()[-1].strip()
        if not pid_text.isdigit():
            raise RuntimeError(f"Phase 2: failed to capture hostlinkd-dm2q-guest PID, got: {res.stdout!r}")
        guest_pid = int(pid_text)

        # Wait briefly for hostlinkd-dm2q-guest to exec, unlink the ephemeral lease file, and enter waitForElevation.
        unlink_deadline = time.monotonic() + scaled(10.0)
        while time.monotonic() < unlink_deadline:
            chk = run_adb(
                adb_bin,
                DEFAULT_USB_ADB,
                ["shell", f"test ! -e {REMOTE_LEASE} && grep -q HOSTLINKD_DM2Q_WAITING_ELEVATE {REMOTE_LOG} 2>/dev/null && echo ready || cat {REMOTE_LOG} 2>/dev/null || true"],
                timeout=5.0,
                check=False,
            )
            if "ready" in chk.stdout:
                break
            time.sleep(0.15)

        # Prime kernel sidtab so elevate-pid resolves u:r:hl_guest_worker:s0.
        run_adb(
            adb_bin,
            DEFAULT_USB_ADB,
            ["shell", "echo -n 'u:r:hl_guest_worker:s0' > /sys/fs/selinux/context"],
            timeout=10.0,
            check=True,
        )

        elevated = send_ctl(ctl_sock, f"elevate-pid {guest_pid}", timeout=10.0)
        log(f"Phase 2: elevated pid={guest_pid} ({elevated})")

        boot_id = wait_probe_ready(probe_sock, timeout=60.0)
        log(f"Phase 2: hostlinkd authenticated probe ready (boot_id={boot_id})")

        # Disconnect temporary USB ADB; from here on EVERYTHING goes over hostlinkd.
        subprocess.run([adb_bin, "disconnect", DEFAULT_USB_ADB], env=adb_env(), capture_output=True, timeout=10.0, check=False)

        log(f"Phase 2: scrubbing temporary ADB state over hostlinkd ({hostlinkd_addr})")
        wait_adb_ready(adb_bin, hostlinkd_addr, timeout=20.0, proc=emu_proc)
        scrub_cmds = [
            "cmd settings put global adb_enabled 0",
            "cmd settings put global development_settings_enabled 0",
            "cmd settings put global install_non_market_apps 0",
            "cmd settings put secure install_non_market_apps 0",
            f"setprop persist.sys.usb.config {DEFAULT_USB_CONFIG}",
            f"setprop sys.usb.config {DEFAULT_USB_CONFIG}",
            "setprop ctl.stop adbd",
        ]
        if TIMEOUT_SCALE > 1:
            # The default of 30 s is over before a slow phone has drawn the home screen. 10 minutes is the longest that Settings offers.
            scrub_cmds.append("cmd settings put system screen_off_timeout 600000")
        for c in scrub_cmds:
            run_adb(adb_bin, hostlinkd_addr, ["shell", c], timeout=15.0, check=False)
        if not keep_setup_wizard:
            # While it is on, it is the Home app. The whole package, because the shell user may not disable one component. Not in
            # phase 1, because Android writes this to disk only some time later.
            run_adb(adb_bin, hostlinkd_addr, ["shell", f"cmd package disable-user --user 0 {SETUP_WIZARD}"], timeout=30.0)

        keep_adbd_stopped(adb_bin, hostlinkd_addr, timeout=120.0)

        # Remove temporary bootstrap ADB keys AFTER adbd and AdbDebuggingManager have settled off.
        run_adb(adb_bin, hostlinkd_addr, ["exec-out", "hostlinkd-scrub-adb-keys"], timeout=15.0, check=True)
        run_adb(
            adb_bin,
            hostlinkd_addr,
            ["shell", f"rm -f {REMOTE_LOG}; sync"],
            timeout=15.0,
            check=True,
        )

        # Enable Wi-Fi and connect to the emulated AP so the golden snapshot restores already online.
        log(f"Phase 2: connecting Wi-Fi to {DEFAULT_WIFI_SSID!r} before snapshot")
        wifi_ip = ensure_wifi_connected(adb_bin, hostlinkd_addr, ssid=DEFAULT_WIFI_SSID, timeout=45.0)
        log(f"Phase 2: Wi-Fi connected on wlan0 ({wifi_ip})")

        state = verify_hostlinkd_invariants(adb_bin, hostlinkd_addr)
        for k, v in state.items():
            log(f"  verify {k}={v}")

        failures: list[str] = []
        expected = {
            "adbd": "stopped",
            "adb_enabled": "0",
            "dev_settings": "0",
            "selinux": "Enforcing",
            "verifiedboot": "green",
            "vbmeta_state": "locked",
            "debuggable": "0",
            "adb_secure": "1",
            "adb_debug_prop": "absent",
            "force_debuggable": "absent",
            "root_adb_keys": "absent",
            "data_adb_keys": "absent",
            "lease_file": "absent",
        }
        for key, want in expected.items():
            if state.get(key) != want:
                failures.append(f"{key}={state.get(key)!r} (expected {want!r})")
        if "hl_guest_worker" not in state.get("hl_ctx", ""):
            failures.append(f"hl_ctx={state.get('hl_ctx')!r} (missing hl_guest_worker)")
        if failures:
            raise RuntimeError("Phase 2 clean invariant check failed: " + "; ".join(failures))

        if TIMEOUT_SCALE > 1:
            log("Phase 2: waiting for the work after the first boot to finish")
            log("Phase 2: " + wait_until_quiet(adb_bin, hostlinkd_addr, QUIET_TIMEOUT_SECONDS))

        # Wake screen & land on One UI Home Screen before snapshotting so launches restore awake & ready.
        run_adb(
            adb_bin,
            hostlinkd_addr,
            [
                "shell",
                "input keyevent KEYCODE_WAKEUP; sleep 0.5; wm dismiss-keyguard; sleep 0.5; "
                "cmd activity start-activity -a android.intent.action.MAIN -c android.intent.category.HOME; sync",
            ],
            timeout=20.0,
            check=False,
        )
        time.sleep(scaled(3.0))
        # Tap power key if wakefulness is still asleep/dozing (AOD).
        wake_chk = run_adb(
            adb_bin,
            hostlinkd_addr,
            ["shell", "dumpsys power | grep -m1 mWakefulness= || true"],
            timeout=10.0,
            check=False,
        )
        if "mWakefulness=Awake" not in wake_chk.stdout:
            send_ctl(ctl_sock, "power", timeout=5.0)
            time.sleep(1.5)
            run_adb(
                adb_bin,
                hostlinkd_addr,
                [
                    "shell",
                    "wm dismiss-keyguard; cmd activity start-activity -a android.intent.action.MAIN -c android.intent.category.HOME; sync",
                ],
                timeout=15.0,
                check=False,
            )
            time.sleep(2.0)

        if not keep_setup_wizard:
            home = run_adb(
                adb_bin,
                hostlinkd_addr,
                ["shell", "cmd package resolve-activity --brief -a android.intent.action.MAIN -c android.intent.category.HOME | tail -n 1"],
                timeout=15.0,
            ).stdout.strip()
            if SETUP_WIZARD in home:
                raise RuntimeError(f"the Setup Wizard is still the Home app: {home}")
            focus = wait_home_focused(adb_bin, hostlinkd_addr)
            log(f"Phase 2: on screen: {focus}")

        # Remove any previous golden snapshot files before writing fresh ones.
        for suffix in ("", ".ram", ".disk", ".disk.k250a", ".disk.hwvault", ".disk.efs-overlay", ".lease", ".meta.json"):
            old = Path(str(snap_path) + suffix)
            if old.exists():
                old.unlink()

        log(f"Phase 2: saving golden snapshot -> {snap_path}")
        log_offset = phase2_log.stat().st_size if phase2_log.exists() else 0
        send_ctl(ctl_sock, f"snapshot {snap_path}", timeout=30.0)

        snap_deadline = time.monotonic() + scaled(60.0)
        snap_ok = False
        while time.monotonic() < snap_deadline:
            if emu_proc.poll() is not None:
                raise RuntimeError(f"Phase 2 emulator exited during snapshot (code {emu_proc.returncode})")
            with phase2_log.open("r", encoding="utf-8", errors="ignore") as f:
                f.seek(log_offset)
                chunk = f.read()
            if f"{b.log_name}: snapshot {snap_path} written:" in chunk:
                snap_ok = True
                break
            if f"{b.log_name}: snapshot {snap_path} refused:" in chunk:
                raise RuntimeError(f"snapshot refused; see {phase2_log}")
            time.sleep(0.3)
        if not snap_ok:
            raise RuntimeError(f"timed out waiting for snapshot completion; see {phase2_log}")

        # Persist matching HLDK lease alongside the golden snapshot (0600).
        shutil.copyfile(lease_path, snap_lease_path)
        os.chmod(snap_lease_path, 0o600)

        meta = {
            "schemaVersion": 1,
            "firmware": str(fw_dir),
            "firmwareName": fw_name,
            "snapshotPath": str(snap_path),
            "leasePath": str(snap_lease_path),
            "sepolicyPath": str(hostlink_sepolicy_path),
            "kernelOffsetsPath": str(offsets_path),
            "keyboxPath": str(keybox_path),
            "keyboxSha256": sha256_file(keybox_path),
            "backend": b.name,
            "cores": GUEST_CORES,
            "firmwareIdentity": firmware_identity(fw_dir),
            "verifiedState": state,
        }
        meta_path = Path(str(snap_path) + ".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        subprocess.run([adb_bin, "disconnect", hostlinkd_addr], env=adb_env(), capture_output=True, timeout=10.0, check=False)
        return state
    finally:
        stop_process(emu_proc, "phase2 dm2q-emu", grace=15.0)
        stop_process(hl_proc, "phase2 hostlinkd-dm2q", grace=10.0)
        emu_log_fh.close()
        hl_log_fh.close()
        if ctl_sock.exists():
            try:
                ctl_sock.unlink()
            except OSError:
                pass


def cmd_setup(args: argparse.Namespace) -> int:
    global TIMEOUT_SCALE
    repo = TOOLS.parent
    b = make_backend(args.backend, repo, args.run_dir)
    TIMEOUT_SCALE = b.timeout_scale
    boot_timeout = args.boot_timeout or b.boot_timeout
    fw_dir = Path(args.firmware)
    if not fw_dir.is_absolute():
        fw_dir = (repo / fw_dir).resolve()
    fw_name = args.name or fw_dir.name

    for req in ("Image", "dtb-dm2q.dtb", "ramdisk.cpio", "disk.img", "cmdline"):
        if not (fw_dir / req).is_file():
            raise RuntimeError(f"missing {fw_dir / req} (run ./tools/setup-macos.sh or ./tools/setup-linux.sh first)")
    if not b.emulator.is_file():
        raise RuntimeError(f"missing {b.emulator} (build with: sh tools/macos/build.sh, or docker compose build)")
    if not b.host_bin.is_file() or not b.guest_bin.is_file():
        raise RuntimeError("missing hostlinkd binaries (build with: ./tools/hostlinkd/build-dm2q.sh, or docker compose build)")

    keybox_path = Path(args.keybox)
    if not keybox_path.is_absolute():
        keybox_path = (repo / keybox_path).resolve()
    if not keybox_path.is_file():
        raise RuntimeError(f"keybox not found: {keybox_path}")

    adb_bin = find_adb()
    adb_pub = ensure_adb_keypair(adb_bin)
    # Clear any stale 127.0.0.1:5555 or 127.0.0.1:15555 transport before booting.
    for ep in (DEFAULT_USB_ADB, args.hostlinkd_addr):
        subprocess.run([adb_bin, "disconnect", ep], env=adb_env(), capture_output=True, timeout=scaled(5.0), check=False)

    run_dir = b.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    offsets_path = run_dir / f"{fw_name}-kernel-offsets.json"
    stock_sepolicy_path = run_dir / f"{fw_name}-stock-sepolicy"
    hostlink_sepolicy_path = run_dir / f"{fw_name}-hostlink-sepolicy"
    disk_path = run_dir / f"{fw_name}-disk.img"
    snap_path = run_dir / f"{fw_name}-ready.snap"
    snap_lease_path = Path(str(snap_path) + ".lease")

    if b.layered:
        # An older snapshot is about to be replaced. It goes first, because both together need twice the room.
        fresh = [*run_dir.glob(f"{fw_name}-fresh-disk.img*")]
        if fresh and not args.discard_fresh:
            raise RuntimeError(
                "the phone of DM2Q_FRESH=1 lives on top of the old snapshot and cannot outlast it; pass --discard-fresh to delete it"
            )
        for old in [*run_dir.glob(f"{fw_name}-ready.snap*"), *fresh]:
            old.unlink()
        free = shutil.disk_usage(run_dir).free
        if free < SNAPSHOT_FREE_BYTES:
            raise RuntimeError(f"{run_dir} has {free >> 30} GB free; the snapshot needs {SNAPSHOT_FREE_BYTES >> 30} GB while it is made")

    if b.name == "hvf":
        log("preparing HVF kernel")
        kernel_path = run_dir / f"{fw_name}-Image-hvf"
        subprocess.run([sys.executable, str(TOOLS / "macos/prepare-kernel.py"), str(fw_dir / "Image"), str(kernel_path)], check=True)
    else:
        kernel_path = fw_dir / "Image"
    log("extracting kernel offsets")
    subprocess.run(
        [sys.executable, str(TOOLS / "extract-kernel-offsets.py"), str(fw_dir / "Image"), "--out", str(offsets_path)],
        check=True,
    )

    dump_live_sepolicy(
        b=b,
        fw_dir=fw_dir,
        fw_name=fw_name,
        kernel_path=kernel_path,
        keybox_path=keybox_path,
        offsets_path=offsets_path,
        stock_sepolicy_path=stock_sepolicy_path,
        hostlink_sepolicy_path=hostlink_sepolicy_path,
    )

    if not args.keep_disk or not disk_path.is_file():
        log(f"making a fresh stock disk -> {disk_path}")
        b.new_disk(fw_dir, disk_path)
    else:
        log(f"reusing existing disk {disk_path} (--keep-disk)")

    phase1_stage(
        b=b,
        fw_dir=fw_dir,
        fw_name=fw_name,
        kernel_path=kernel_path,
        disk_path=disk_path,
        keybox_path=keybox_path,
        offsets_path=offsets_path,
        hostlink_sepolicy_path=hostlink_sepolicy_path,
        adb_bin=adb_bin,
        adb_pub_path=adb_pub,
        keep_setup_wizard=args.keep_setup_wizard,
        boot_timeout=boot_timeout,
    )

    phase2_clean_bake(
        b=b,
        fw_dir=fw_dir,
        fw_name=fw_name,
        kernel_path=kernel_path,
        disk_path=disk_path,
        keybox_path=keybox_path,
        offsets_path=offsets_path,
        hostlink_sepolicy_path=hostlink_sepolicy_path,
        adb_bin=adb_bin,
        hostlinkd_addr=args.hostlinkd_addr,
        snap_path=snap_path,
        snap_lease_path=snap_lease_path,
        keep_setup_wizard=args.keep_setup_wizard,
        boot_timeout=boot_timeout,
    )

    snap_disk = Path(str(snap_path) + ".disk")
    if b.layered:
        # Every launch starts with an empty layer over the snapshot's disk.
        for path in (disk_path, *sidecars(disk_path)):
            path.unlink(missing_ok=True)
    elif snap_disk.is_file():
        # Sync working disk & sidecars with the saved snapshot disk so immediate launch matches.
        apfs_clone(snap_disk, disk_path)
        for src_sc, dst_sc in zip(sidecars(snap_disk), sidecars(disk_path)):
            if src_sc.is_file():
                apfs_clone(src_sc, dst_sc)
            elif dst_sc.exists():
                dst_sc.unlink()

    log("Done! Zero-cold-boot-prop hostlinkd snapshot is ready:")
    log(f"  snapshot : {snap_path}")
    log(f"  lease    : {snap_lease_path}")
    log(f"  sepolicy : {hostlink_sepolicy_path}")
    log("Launch anytime with: " + ("sh tools/macos/run-with-viewer.sh" if b.name == "hvf" else "docker compose up -d"))
    log("hostlinkd will come up automatically on 127.0.0.1:15555 with USB debugging OFF.")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Whether the ready snapshot fits this firmware (exit status 3: there is none, 4: another firmware) and keybox (5)."""
    b = make_backend(args.backend, TOOLS.parent, args.run_dir)
    snap = b.run_dir / f"{args.name}-ready.snap"
    needed = [Path(str(snap) + suffix) for suffix in ("", ".ram", ".disk", ".lease", ".meta.json")]
    needed += [b.run_dir / f"{args.name}-hostlink-sepolicy", b.run_dir / f"{args.name}-kernel-offsets.json"]
    if not all(path.is_file() for path in needed):
        print("no ready snapshot")
        return 3
    meta = json.loads(needed[4].read_text(encoding="utf-8"))
    if meta.get("firmwareIdentity") != firmware_identity(Path(args.firmware)):
        print(f"{snap} was made from another firmware directory")
        return 4
    if args.keybox and Path(args.keybox).is_file() and meta.get("keyboxSha256") != sha256_file(Path(args.keybox)):
        print(f"{snap} was made with another keybox")
        return 5
    print("ready")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    adb_bin = find_adb()
    wait_adb_ready(adb_bin, args.serial, timeout=20.0)
    state = verify_hostlinkd_invariants(adb_bin, args.serial)
    for k, v in state.items():
        print(f"{k}={v}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup", help="Run clean 2-phase bootstrap and bake run-macos/<fw>-ready.snap")
    p_setup.add_argument("--firmware", default="boot-inputs/stock", help="Firmware input directory (default: boot-inputs/stock)")
    p_setup.add_argument("--keybox", default=os.environ.get("DM2Q_KEYBOX", "tools/macos/aosp-keybox.xml"), help="Attestation keybox XML path")
    p_setup.add_argument("--hostlinkd-addr", default=DEFAULT_HOSTLINKD_ADDR, help="hostlinkd loopback address (default: 127.0.0.1:15555)")
    p_setup.add_argument("--boot-timeout", type=float, default=None, help="Per-phase boot timeout in seconds (default: 240 with hvf, 3600 with x86-jit)")
    p_setup.add_argument("--name", default=None, help="Name of the output files (default: the firmware directory's)")
    p_setup.add_argument("--keep-disk", action="store_true", help="Reuse existing run-macos/<fw>-disk.img instead of cloning fresh")
    p_setup.add_argument("--keep-setup-wizard", action="store_true", help="Do not mark Setup Wizard complete during staging")

    p_setup.add_argument("--discard-fresh", action="store_true", help="With x86-jit: delete the DM2Q_FRESH=1 disk that needs the old snapshot")

    p_check = sub.add_parser("check", help="Tell whether the ready snapshot fits the firmware and keybox")
    p_check.add_argument("--firmware", default="boot-inputs/stock")
    p_check.add_argument("--name", default="stock")
    p_check.add_argument("--keybox", default=None)

    for p in (p_setup, p_check):
        p.add_argument("--backend", choices=("hvf", "x86-jit"), default="hvf" if sys.platform == "darwin" else "x86-jit")
        p.add_argument("--run-dir", default=None, help="Where the output goes (default: run-macos, or /data/ready with x86-jit)")

    p_verify = sub.add_parser("verify", help="Verify running guest invariants over hostlinkd")
    p_verify.add_argument("--serial", default=DEFAULT_HOSTLINKD_ADDR, help="ADB/hostlinkd endpoint (default: 127.0.0.1:15555)")

    args = parser.parse_args(argv)
    if args.cmd == "setup":
        return cmd_setup(args)
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
