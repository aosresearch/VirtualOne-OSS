#!/bin/sh
# Starts the emulator with the browser viewer and the TCP ports for adb and the control socket. The emulator's exit status is the
# container's.
#
#   FIRMWARE_DIR    what tools/build-firmware.py wrote (default /firmware); it is only read
#   DATA_DIR        the phone's own disk, caches and logs (default /data)
#   DM2Q_CORES      guest cores (default 8)
#   DM2Q_BACKEND    auto, x86-jit or interpreter (default auto)
#   DM2Q_KEYBOX     attestation keybox (default: the public AOSP test keybox)
#   DM2Q_HOSTLINKD  auto (default) restores the ready snapshot of tools/setup-linux.sh with hostlinkd, if there is one. 0 never does.
#                   1 starts hostlinkd without a snapshot too. Its lease is DATA_DIR/link/lease; the guest daemon needs a copy and root
#   DM2Q_FRESH      1 boots from disk even if there is a ready snapshot. That phone keeps its changes; the snapshot starts anew each time
#
# Ports: 8080 viewer, 7555 control socket, 25555 the phone's adb, 25556 hostlinkd's adb (or 25555's without hostlinkd). None has a
# password.
#
# Arguments go to dm2q-emu after the ones below. "dm2q-emu ..." as the command runs it with those arguments only, and any
# other program name that is not an option runs in its place.
set -eu

case "${1:-}" in
    ''|-*) ;;
    *) exec "$@" ;;
esac

firmware="${FIRMWARE_DIR:-/firmware}"
data="${DATA_DIR:-/data}"
for input in Image dtb-dm2q.dtb ramdisk.cpio disk.img cmdline; do
    if [ ! -f "$firmware/$input" ]; then
        echo "Missing $firmware/$input. Build the boot inputs from your own firmware with tools/build-firmware.py and mount them at $firmware." >&2
        exit 1
    fi
done

if [ ! -w "$data" ]; then
    echo "User $(id -u) cannot write to $data. The volume belongs to the DM2Q_UID that first used it: set that one again." >&2
    exit 1
fi
mkdir -p "$data/cache" "$data/run"
keybox="${DM2Q_KEYBOX:-/opt/dm2q/aosp-keybox.xml}"
cores="${DM2Q_CORES:-8}"
hostlinkd="${DM2Q_HOSTLINKD:-auto}"
snap="$data/ready/stock-ready.snap"

# Whether to use the ready snapshot, or its disk with DM2Q_FRESH=1.
ready=0
if [ "$hostlinkd" != 0 ] && [ "${DM2Q_BACKEND:-auto}" != interpreter ] && [ -f "$snap" ]; then
    ready=1
    for argument in "$@"; do
        case "$argument" in --snapshot-load|--adb|--hostlinkd-socket|--disk|--disk-base) ready=0 ;; esac
    done
fi
# A phone that was booted from disk before there was a snapshot stays the one that DM2Q_FRESH=1 boots.
if [ "${DM2Q_FRESH:-0}" = 1 ] && [ -f "$data/disk.img" ]; then
    ready=0
fi
if [ "$ready" = 1 ]; then
    check=0
    reason="$(python3 /opt/dm2q/tools/bootstrap-hostlinkd.py check --backend x86-jit --name stock --firmware "$firmware" --keybox "$keybox")" || check=$?
    case "$check" in
        0) ;;
        3) ready=0 ;;
        5) echo "Note: $reason. Run ./tools/setup-linux.sh --keybox PATH to make one with this keybox." >&2 ;;
        *) echo "$reason. Run ./tools/setup-linux.sh again, or set DM2Q_HOSTLINKD=0 to boot without it." >&2; exit 1 ;;
    esac
fi

# The snapshot's disk and the stock image below it are only read. What the phone changes goes to a layer of its own.
new_layer() {
    rm -f "$1" "$1.k250a" "$1.hwvault" "$1.efs-overlay"
    for part in k250a hwvault efs-overlay; do
        if [ -f "$snap.disk.$part" ]; then cp "$snap.disk.$part" "$1.$part"; fi
    done
}
restore=0
if [ "$ready" = 1 ]; then
    set -- --disk-base "$firmware/disk.img" --disk-base "$snap.disk" "$@"
    if [ "${DM2Q_FRESH:-0}" = 1 ]; then
        disk="$data/ready/stock-fresh-disk.img"
        [ -f "$disk" ] || new_layer "$disk"
    else
        restore=1
        disk="$data/ready/stock-disk.img"
        new_layer "$disk"
    fi
else
    disk="$data/disk.img"
    if [ ! -f "$disk" ]; then
        echo "Making the phone's own copy of the disk in $data"
        cp --sparse=always --reflink=auto "$firmware/disk.img" "$disk.partial"
        chmod u+w "$disk.partial"
        mv "$disk.partial" "$disk"
    fi
fi
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$data/cache}"
export DM2Q_SPIRV_CACHE_DIR="${DM2Q_SPIRV_CACHE_DIR:-$data/cache/shaders}"
export DM2Q_SLOT="${DM2Q_SLOT:-docker}"

control="$data/run/control.sock"
helpers=

# The emulator and hostlinkd listen on the container's own loopback only, where Docker's port forwarding does not reach.
forward() {
    socat "TCP-LISTEN:$1,fork,reuseaddr" "$2" &
    helpers="$helpers $!"
}
forward 7555 "UNIX-CONNECT:$control"
forward 25555 TCP:127.0.0.1:5555

if [ "$restore" = 1 ] || [ "$hostlinkd" = 1 ]; then
    link="$data/link"
    [ "$restore" = 0 ] || link="$data/ready/link"
    mkdir -p "$link"
    chmod 700 "$link"
    if [ "$restore" = 1 ]; then
        # The guest daemon in the snapshot is already running with this lease.
        install -m 600 "$snap.lease" "$link/lease"
        if [ "$cores" != 8 ]; then
            echo "Note: the ready snapshot has 8 cores, so DM2Q_CORES=$cores has no effect. It has with DM2Q_FRESH=1." >&2
            cores=8
        fi
        # Its layer is empty, so the disk is the snapshot's although the file is not.
        set -- --snapshot-load "$snap" --snapshot-ignore-disk --no-emulator-announce \
            --sepolicy-ram "$data/ready/stock-hostlink-sepolicy" --sepolicy-profile "$data/ready/stock-kernel-offsets.json" "$@"
        echo "Restoring $snap"
    fi
    [ -f "$link/lease" ] || hostlinkd-dm2q new-lease "$link/lease"
    rm -f "$link/pipe.sock"
    set -- --hostlinkd-socket "$link/pipe.sock" "$@"
    hostlinkd-dm2q --pipe-socket "$link/pipe.sock" --lease-file "$link/lease" --listen 127.0.0.1:15555 &
    helpers="$helpers $!"
    forward 25556 TCP:127.0.0.1:15555
else
    forward 25556 TCP:127.0.0.1:5555
fi

# The stock kernel does not start without the RKP model. The interpreter has none, so it only runs the first moments of the boot. It runs
# 32-bit code by itself and refuses --arm32.
if [ "${DM2Q_BACKEND:-auto}" != interpreter ]; then
    set -- --samsung-rkp --arm32 "$@"
fi

python3 /opt/dm2q/viewer.py --socket "$control" --listen 0.0.0.0:8080 &
helpers="$helpers $!"

cmdline="$(cat "$firmware/cmdline")"
bootloader_id="S916BXXSAGZL3"
if [ -f "$firmware/extraction.json" ]; then
    detected_bl="$(python3 -c '
import json, sys
for r in json.load(open(sys.argv[1])):
    a = r.get("archive", "")
    if a.startswith("BL_"):
        p = a.split("_")
        if len(p) >= 2 and p[1]:
            print(p[1])
            break
' "$firmware/extraction.json" 2>/dev/null || true)"
    if [ -n "$detected_bl" ]; then
        bootloader_id="$detected_bl"
    fi
fi
for boot_arg in \
    "androidboot.baseband=msm" \
    "androidboot.bootloader=${bootloader_id}" \
    "androidboot.em.did=205c8a71b3e4019a" \
    "androidboot.em.status=0x0" \
    "androidboot.veritymode.managed=yes" \
    "androidboot.selinux=enforcing" \
    "androidboot.fmp_config=1" \
    "androidboot.dp_fw_check=1"; do
    boot_key="${boot_arg%%=*}"
    case " $cmdline " in
        *" ${boot_key}="*) ;;
        *) cmdline="${cmdline} ${boot_arg}" ;;
    esac
done

dm2q-emu --backend "${DM2Q_BACKEND:-auto}" --display headless --cores "$cores" \
    --kernel "$firmware/Image" --dtb "$firmware/dtb-dm2q.dtb" --initrd "$firmware/ramdisk.cpio" \
    --disk "$disk" --keybox "$keybox" --append "$cmdline" \
    --control-socket "$control" "$@" &
emulator=$!

trap 'kill -TERM "$emulator" 2>/dev/null || true' TERM INT
status=0
wait "$emulator" || status=$?
# A signal ends wait early; the emulator still has to close its disk.
while kill -0 "$emulator" 2>/dev/null; do
    status=0
    wait "$emulator" || status=$?
done
# shellcheck disable=SC2086
kill $helpers 2>/dev/null || true
exit "$status"
