# Stealth Control with `hostlinkd` (Automatic & Manual Setup)

## Why `hostlinkd` Instead of USB Debugging?

Mobile security and anti-tamper checks look for two classes of debugging artifacts:

1. **USB debugging / `adbd` runtime state:** `init.svc.adbd=running`, `settings global adb_enabled=1`, `development_settings_enabled=1`, `persist.sys.usb.config=...,adb`, and an active USB ADB gadget interface.
2. **Cold-boot debug properties:** booting with `--adb` appends `/adb_debug.prop` (`ro.debuggable=1`) and unlocked boot state into that boot's initramfs, which detectors flag even after `adbd` stops.

`hostlinkd` replaces USB `adbd` with an out-of-band, mutual-HMAC-SHA256 authenticated multiplexed ADB bridge over an emulated serial link (`--hostlinkd-socket` -> `/dev/ttyHS2` -> `hostlinkd-dm2q-guest`). Android stays on **100% unmodified stock firmware** with `Verified Boot Green`, `SELinux Enforcing`, `ro.debuggable=0`, `ro.adb.secure=1`, `init.svc.adbd=stopped`, and `adb_enabled=0`.

## Automatic Setup (macOS Apple Silicon)

`./tools/setup-macos.sh` runs `./tools/setup-hostlinkd.sh` automatically at the end of setup. You can also run `./tools/setup-hostlinkd.sh` standalone anytime (for example, to bake a different attestation keybox or after a firmware update):

```sh
./tools/setup-hostlinkd.sh
# Or with your own authorized attestation keybox:
./tools/setup-hostlinkd.sh --keybox /path/to/your-keybox.xml
```

What `./tools/setup-hostlinkd.sh` does:
1. **Extract kernel offsets & live SELinux policy:** extracts BTF/kallsyms offsets (`tools/extract-kernel-offsets.py`), captures the exact binary SELinux policy `init` loads at boot (`--sepolicy-dump`, ~3 s), and builds an in-RAM augmented policy (`tools/build-hostlink-sepolicy.py`) adding only one non-permissive `hl_guest_worker` domain. `disk.img`, `system`, `vendor`, `odm`, `boot`, and `vbmeta` are never modified.
2. **Phase 1 (temporary staging boot):** boots headless with `--adb --lock-state unlocked`, stages `/data/local/tmp/hostlinkd-dm2q-guest`, writes a temporary `/data/misc/adb/adb_keys` for Phase 2, completes Setup Wizard, and shuts down.
3. **Phase 2 (clean locked cold boot, zero cold-boot debug props):** boots locked with no `--adb` (`ro.debuggable=0`, `ro.adb.secure=1`, `verifiedbootstate=green`, no `/adb_debug.prop`), starts `hostlinkd-dm2q-guest` with an ephemeral `0600` HLDK lease (`--unlink-lease`), elevates only that PID via `elevate-pid` over the control socket, disconnects USB ADB, scrubs all temporary ADB settings and keys over `hostlinkd`, verifies all clean invariants, and saves `run-macos/stock-ready.snap` + `run-macos/stock-ready.snap.lease`.
4. **One-touch launch afterwards:** `./tools/macos/run-with-viewer.sh`, `./tools/macos/run-stock.sh`, and `virtual start` automatically launch `hostlinkd-dm2q` on `127.0.0.1:15555` and restore `stock-ready.snap` in ~1–2 s. `virtual` CLI/MCP and `./tools/run-validation-suite.sh` automatically prefer `127.0.0.1:15555`.

Pass `--fresh` to `run-stock.sh` or `run-with-viewer.sh` to bypass the snapshot and cold-boot from disk.

## Automatic Setup (Linux `x86_64` Docker)

`./tools/setup-linux.sh` runs the same steps inside the container, with the x86 JIT instead of Hypervisor.framework. Everything it makes is in `/data/ready` in the volume `dm2q-data`:

```sh
./tools/setup-linux.sh                                       # or with --keybox /path/to/your-keybox.xml
docker compose up -d                                         # restores stock-ready.snap, hostlinkd on 127.0.0.1:15555
python3 tools/bootstrap-hostlinkd.py verify                  # adbd=stopped, selinux=Enforcing, verifiedboot=green, ...
```

- The snapshot's disk holds only the blocks that differ from `boot-inputs/stock/disk.img`. If you replace the boot inputs, run the setup again.
- Run the setup again with another `--keybox` to make a new snapshot. Without a change it keeps the one you have, unless you pass `--rebake`.
- `DM2Q_FRESH=1 docker compose up -d` cold-boots from disk, and `./tools/setup-linux.sh --no-hostlinkd` does without the snapshot altogether.

## Manual Setup Fallback (If Automatic Setup Fails)

If `./tools/setup-hostlinkd.sh` fails on a different firmware build or you want to step through it by hand, you have two fallback options.

### Option A: Step-by-step manual `hostlinkd` setup (macOS HVF)

1. **Build the binaries and prepare kernel artifacts:**
   ```sh
   sh tools/macos/build.sh
   ./tools/hostlinkd/build-dm2q.sh
   mkdir -p run-macos
   python3 tools/macos/prepare-kernel.py boot-inputs/stock/Image run-macos/stock-Image-hvf
   python3 tools/extract-kernel-offsets.py boot-inputs/stock/Image --out run-macos/stock-kernel-offsets.json
   cp -c boot-inputs/stock/disk.img run-macos/stock-disk.img
   ```

2. **Dump the live binary SELinux policy and build the augmented in-RAM policy:**
   ```sh
   cp -c run-macos/stock-disk.img run-macos/dump-disk.img
   build-macos/dm2q-emu --backend hvf --display headless --samsung-rkp --arm32 --cores 8 \
       --kernel run-macos/stock-Image-hvf --dtb boot-inputs/stock/dtb-dm2q.dtb \
       --initrd boot-inputs/stock/ramdisk.cpio --disk run-macos/dump-disk.img \
       --append "$(cat boot-inputs/stock/cmdline)" \
       --sepolicy-dump run-macos/stock-stock-sepolicy \
       --sepolicy-profile run-macos/stock-kernel-offsets.json \
       --control-socket run-macos/dump.sock --run-seconds 10
   rm -f run-macos/dump-disk.img* run-macos/dump.sock

   python3 tools/build-hostlink-sepolicy.py \
       --in run-macos/stock-stock-sepolicy \
       --out run-macos/stock-hostlink-sepolicy
   ```

3. **Create a private `0700` link directory, generate an HLDK lease, and start `hostlinkd-dm2q`:**
   ```sh
   mkdir -p -m 700 run-macos/link
   rm -f run-macos/link/lease run-macos/link/pipe.sock run-macos/link/probe.sock
   tools/hostlinkd/bin/hostlinkd-dm2q new-lease run-macos/link/lease
   tools/hostlinkd/bin/hostlinkd-dm2q \
       --listen 127.0.0.1:15555 \
       --pipe-socket "$PWD/run-macos/link/pipe.sock" \
       --lease-file "$PWD/run-macos/link/lease" \
       --probe-listen "$PWD/run-macos/link/probe.sock" &
   ```

4. **Boot clean and locked with `--hostlinkd-socket` and `--sepolicy-ram`:**
   ```sh
   build-macos/dm2q-emu --backend hvf --display window --samsung-rkp --arm32 --cores 8 \
       --kernel run-macos/stock-Image-hvf --dtb boot-inputs/stock/dtb-dm2q.dtb \
       --initrd boot-inputs/stock/ramdisk.cpio --disk run-macos/stock-disk.img \
       --keybox tools/macos/aosp-keybox.xml \
       --append "$(cat boot-inputs/stock/cmdline)" \
       --no-emulator-announce \
       --hostlinkd-socket "$PWD/run-macos/link/pipe.sock" \
       --sepolicy-ram run-macos/stock-hostlink-sepolicy \
       --sepolicy-profile run-macos/stock-kernel-offsets.json \
       --control-socket run-macos/stock.sock
   ```
   Verify the in-RAM policy swapped cleanly (`swapped=1`, `enforcing=1`):
   ```sh
   python3 tools/dm2q-ctl.py --socket run-macos/stock.sock --raw "sepolicy-ram status"
   ```

5. **Temporarily enable USB debugging in Android Settings**, authorize your Mac once on screen, then stage and elevate `hostlinkd-dm2q-guest`:
   ```sh
   adb connect 127.0.0.1:5555
   adb -s 127.0.0.1:5555 push tools/hostlinkd/bin/hostlinkd-dm2q-guest /data/local/tmp/hostlinkd-dm2q-guest
   adb -s 127.0.0.1:5555 shell chmod 0755 /data/local/tmp/hostlinkd-dm2q-guest
   adb -s 127.0.0.1:5555 push run-macos/link/lease /data/local/tmp/.hl-lease
   adb -s 127.0.0.1:5555 shell chmod 0600 /data/local/tmp/.hl-lease
   adb -s 127.0.0.1:5555 shell "echo -n 'u:r:hl_guest_worker:s0' > /sys/fs/selinux/context"
   GUEST_PID="$(adb -s 127.0.0.1:5555 shell "trap '' HUP; /data/local/tmp/hostlinkd-dm2q-guest --device /dev/ttyHS2 --lease-file /data/local/tmp/.hl-lease --unlink-lease </dev/null >/data/local/tmp/.hl-guest.log 2>&1 & echo \$!" | tr -d '\r\n')"
   python3 tools/dm2q-ctl.py --socket run-macos/stock.sock --raw "elevate-pid $GUEST_PID"
   adb disconnect 127.0.0.1:5555
   ```

6. **Scrub USB debugging over `hostlinkd` (`127.0.0.1:15555`) and save a reusable snapshot:**
   ```sh
   adb connect 127.0.0.1:15555
   adb -s 127.0.0.1:15555 shell "cmd settings put global adb_enabled 0; cmd settings put global development_settings_enabled 0; setprop persist.sys.usb.config mtp,conn_gadget; setprop sys.usb.config mtp,conn_gadget; setprop ctl.stop adbd"
   adb -s 127.0.0.1:15555 exec-out hostlinkd-scrub-adb-keys
   python3 tools/bootstrap-hostlinkd.py verify --serial 127.0.0.1:15555

   # Optional: save as the auto-loaded ready snapshot
   python3 tools/dm2q-ctl.py --socket run-macos/stock.sock --snapshot "$PWD/run-macos/stock-ready.snap"
   cp run-macos/link/lease run-macos/stock-ready.snap.lease
   chmod 600 run-macos/stock-ready.snap.lease
   ```

### Option B: Plain stock boot without `hostlinkd` (manual USB ADB)

If you want to skip `hostlinkd` altogether:

```sh
# macOS: skip hostlinkd during setup and cold-boot stock firmware
./tools/setup-macos.sh --no-hostlinkd
./tools/macos/run-with-viewer.sh --fresh --keybox /path/to/your-keybox.xml

# Linux
./tools/setup-linux.sh --no-hostlinkd
docker compose up -d
```

Then enable **Settings -> About phone -> Software information -> tap Build number 7 times -> Developer options -> USB debugging**, connect with `adb connect 127.0.0.1:5555`, install your APKs, and toggle **USB debugging / Developer options** back off before running security detectors.

## Need Help?

Join the community support channel on Telegram: <https://t.me/aosresearch>
