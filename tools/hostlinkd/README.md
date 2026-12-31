# hostlinkd

ADB for dm2q-emu over a serial port, without adbd in the guest. License:
[Apache-2.0](LICENSE), unlike the rest of the repository.

```
adb -> hostlinkd-dm2q (Mac) -> --hostlinkd-socket of dm2q-emu -> /dev/ttyHS2 -> hostlinkd-dm2q-guest (Android)
```

- `hostlinkd-dm2q` speaks the ADB protocol on a TCP port of 127.0.0.1 or on a
  private Unix socket.
- `hostlinkd-dm2q-guest` runs shells, `adb push`/`pull` and forwarded
  connections in the guest.
- Between them, all streams share one framed link with checksums and flow
  control. Each stream starts with a mutual HMAC-SHA256 exchange over a key that
  both sides read from a private file, the lease.

## What the guest needs

The guest daemon has to run as root, under enforcing SELinux, in a domain that
may open `/dev/ttyHS2`.

- **On macOS (Apple Silicon / HVF):** `./tools/setup-hostlinkd.sh` (run
  automatically by `./tools/setup-macos.sh`) handles this automatically on
  unmodified stock firmware via `dm2q-emu`'s in-RAM SELinux policy loader
  (`--sepolicy-ram`) and scoped guest elevation (`elevate-pid`), then scrubs all
  temporary ADB state over `hostlinkd` and saves `run-macos/stock-ready.snap`.
  Subsequent launches via `run-stock.sh` / `run-with-viewer.sh` restore the
  snapshot and bring up `hostlinkd-dm2q` on `127.0.0.1:15555` automatically.
  See [docs/STEALTH_HOSTLINKD.md](../../docs/STEALTH_HOSTLINKD.md) for how it
  works and manual fallback steps.
- **On Linux (`x86_64` Docker):** `./tools/setup-linux.sh` does the same inside the
  container with the x86 JIT, and `docker compose up -d` restores the snapshot and
  publishes `hostlinkd-dm2q` on `127.0.0.1:15555`. The interpreter backend
  (`DM2Q_BACKEND=interpreter`) has no in-RAM SELinux hook.

## Build and test

Go 1.22 or newer:

```sh
./build-dm2q.sh            # bin/hostlinkd-dm2q and bin/hostlinkd-dm2q-guest
go test ./...              # the host side and the link, on macOS or Linux
go test -tags hl_dm2q_guest ./...   # the guest side, on Linux only
```

## Use

```sh
mkdir -p -m 700 run-macos/link
tools/hostlinkd/bin/hostlinkd-dm2q new-lease run-macos/link/lease
sh tools/macos/run-stock.sh --hostlinkd-socket "$PWD/run-macos/link/pipe.sock"
```

In the guest, as root, with a copy of the lease (it is deleted once read):

```sh
hostlinkd-dm2q-guest --lease-file /data/local/tmp/lease
```

On the Mac, in another terminal:

```sh
tools/hostlinkd/bin/hostlinkd-dm2q --pipe-socket "$PWD/run-macos/link/pipe.sock" --lease-file run-macos/link/lease
adb connect 127.0.0.1:15555
```

It may start before the emulator and connects again after a restart or a rewind.
The sockets have to be in a directory with mode 0700. ADB on port 15555 asks for
no key, so any program on the Mac can use it; `--listen unix:PATH` keeps it to
your user.

## Clock

Each new link sets the guest's clock to the host's time before the first command
runs, because a restored snapshot still has the old time. `--clock frozen` (or
`HOSTLINKD_DM2Q_CLOCK=frozen`) leaves it alone. With `--probe-listen PATH`,
`hostlinkd-dm2q set-time --probe-socket PATH` sets it again.

## Services

`shell` with and without v2, a terminal, window size and exit status; `exec`;
`sync` (STAT, LIST, SEND, RECV and their v2 forms where they exist; no
compression, no symlinks); `tcp:` and `localabstract:` forwarding; `reboot`.
`remount` is refused.
