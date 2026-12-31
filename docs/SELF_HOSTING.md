# Self-hosting

| Your computer | What runs in Docker | Compose file |
| --- | --- | --- |
| Linux on x86-64 | everything | `docker-compose.yml` |
| Mac with Apple silicon | at most the web page | `docker-compose.macos.yml` |

There is no backend for Linux on ARM64. Do not run the x86-64 image on a Mac
through Docker and Rosetta: Rosetta stops a program with a bus error at a locked
x86 instruction whose operand crosses 16 bytes, and the JIT's code contains such
instructions. `X86JitDiffTest` fails there for this reason.

**There is no password anywhere. Whoever reaches one of the ports controls the
phone.** Every port is on 127.0.0.1, where other users and programs of the same
computer can still use it. For another machine, use an SSH tunnel, for example
`ssh -L 8080:127.0.0.1:8080 your-host`. Do not publish the ports.

## Linux: everything in one container

```sh
./tools/setup-linux.sh
docker compose up -d
```

The setup downloads the firmware (or takes yours with `--firmware`), builds the image,
and boots the phone twice to make a **ready snapshot**: Setup Wizard done, home screen
open, Wi-Fi on, [hostlinkd](STEALTH_HOSTLINKD.md) instead of USB debugging. That takes
about 30 minutes on 16 vCPUs, once, and 30 GB of free space in Docker's volumes. Android's
work after the first boot (app updates, indexing) gets up to 10 of those minutes. What is
left of it goes on after a restore, and the phone is slow until it is done.

| Start | What you get |
| --- | --- |
| `docker compose up -d` | the snapshot, within seconds. **Each start begins there again**; what you changed is gone |
| `DM2Q_FRESH=1 docker compose up -d` | a cold boot from disk, minutes long, of a phone that keeps its changes |
| after `./tools/setup-linux.sh --no-hostlinkd` | always a cold boot, with the Setup Wizard, adb over USB only |

```
127.0.0.1:8080 -> viewer.py        -> control socket -+
127.0.0.1:7555 -> socat            -> control socket -+-> dm2q-emu
127.0.0.1:5555 -> socat (25555)    -> 127.0.0.1:5555 -+
127.0.0.1:15555 -> socat (25556)   -> hostlinkd-dm2q -+
```

| In the container | |
| --- | --- |
| `/firmware` | your boot inputs, read-only (`FIRMWARE_DIR`, default `./boot-inputs/stock`) |
| `/data` | the volume `dm2q-data`: the ready snapshot, the phone's own disk, caches, sockets |
| `/exchange` | `./exchange` of the checkout, for screenshots and snapshots |

`docker compose down -v` deletes the volume, and with it the phone.

The container runs as the user who ran the setup, so that the files in `./exchange`
belong to you. The setup writes this and its other choices to `.env`, which Compose
reads. With rootless Docker, root in the container is you outside it: run the setup
with `DM2Q_UID=0 DM2Q_GID=0`.

Other variables: `DM2Q_CORES` (default 8; the snapshot always has 8), `DM2Q_BACKEND`,
`VIEWER_PORT`, `ADB_PORT`, `CONTROL_PORT`, `HOSTLINKD_PORT`. `tools/docker/entrypoint.sh` lists what the image
itself reads.

### Command line and coding agents

```sh
export DM2Q_CONTROL_SOCKET=127.0.0.1:7555 DM2Q_SHARED_DIR=$PWD/exchange:/exchange
virtual screenshot home.png
```

Port 7555 is the emulator's raw control socket. Unlike the viewer, it also takes
commands that write files, such as snapshots, in the container.

### Graphics

Lavapipe draws on the CPU, which works everywhere and is slow. For an Intel or AMD
GPU, uncomment `devices` and `group_add` in `docker-compose.yml` and set
`RENDER_GID=$(stat -c %g /dev/dri/renderD128)`.

### hostlinkd

With the ready snapshot, [hostlinkd](../tools/hostlinkd/README.md) runs by itself on
`127.0.0.1:15555`, and `virtual` prefers it. Without hostlinkd that port leads to the
phone's USB adb, like 5555. See [STEALTH_HOSTLINKD.md](STEALTH_HOSTLINKD.md).

To start the guest half in a phone by other means, set `DM2Q_HOSTLINKD=1` and
`DM2Q_FRESH=1`: the container then makes a lease in `/data/link/lease`. The guest half
is `/opt/dm2q/hostlinkd/hostlinkd-dm2q-guest` in the image, and it needs root.

## Mac: the emulator outside, the page wherever you like

`tools/viewer/viewer.py` shows the phone on a web page and sends touches and the
power and volume keys back. It is one file and needs only Python 3. It asks the
emulator for PNG screenshots, so it is meant for control and demos, not for video,
and has no sound. The emulator has to run with `--display window`, which is what
`run-stock.sh` does.

```sh
sh tools/macos/run-with-viewer.sh --firmware boot-inputs/stock
```

If you ran `./tools/setup-macos.sh` or `./tools/setup-hostlinkd.sh`, `run-stock.sh` automatically starts `hostlinkd-dm2q` on `127.0.0.1:15555` and restores `run-macos/stock-ready.snap` in ~1–2 s with USB debugging OFF and zero cold-boot debug properties (pass `--fresh` to bypass the snapshot, or re-run `DM2Q_KEYBOX=/path/to/keybox.xml ./tools/setup-hostlinkd.sh` to bake a different keybox).

Then open <http://localhost:8080>. In the native Mac window, press **`P`** (or **`Ctrl+Option+P`**) for the power button (tap to wake a sleeping screen or lock; hold for the power menu) and **`Ctrl+Option+Up` / `Down`** for volume. For an emulator that is already running:

```sh
python3 tools/viewer/viewer.py --socket run-macos/stock.sock
```

The socket has the name of the firmware directory.

### Page in a container

```sh
sh tools/macos/run-with-viewer.sh --docker --firmware boot-inputs/stock
```

Only the web page runs in the container. Docker Desktop cannot pass a Unix socket
of the Mac into a container, so a second viewer on the Mac offers the control
socket over TCP:

```
browser -> 127.0.0.1:8080 -> container: viewer.py --connect host.docker.internal:8081
        -> Mac: viewer.py --bridge on 127.0.0.1:8081 -> run-macos/stock.sock -> dm2q-emu
```

By hand:

```sh
python3 tools/viewer/viewer.py --socket run-macos/stock.sock --bridge
docker compose -f docker-compose.macos.yml up --build
```

`host.docker.internal` reaches a port on the Mac's 127.0.0.1 with Docker Desktop.
If another container runtime does not do that, start the bridge with `--listen`
and the address of the runtime's network on the Mac.

adb goes to the emulator on the Mac, not through the container:
`adb connect 127.0.0.1:5555`.

## What the viewer accepts

- Touches and the power and volume keys. Neither port 8080 nor the bridge on 8081
  takes commands that read or write files, such as snapshots and RAM dumps.
- The page refuses unknown host names and requests from other web sites. A reverse
  proxy that adds a login needs `--allow-host NAME`.
