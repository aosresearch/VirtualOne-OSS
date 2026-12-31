#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
firmware=boot-inputs/stock
fresh=0
no_hostlinkd=0
keybox="${DM2Q_KEYBOX:-}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --firmware)
            firmware="${2:?--firmware needs a directory}"
            shift 2
            ;;
        --keybox)
            keybox="${2:?--keybox needs a path}"
            shift 2
            ;;
        --fresh)
            fresh=1
            shift
            ;;
        --no-hostlinkd)
            no_hostlinkd=1
            shift
            ;;
        *)
            break
            ;;
    esac
done
for input in Image dtb-dm2q.dtb ramdisk.cpio disk.img cmdline; do
    if [ ! -f "$firmware/$input" ]; then
        echo "Missing $firmware/$input (build it with python3 tools/build-firmware.py ZIP $firmware)" >&2
        exit 1
    fi
done
if [ ! -x build-macos/dm2q-emu ]; then
    echo 'Build first with sh tools/macos/build.sh' >&2
    exit 1
fi
mkdir -p run-macos
fw_name="$(basename "$firmware")"
disk="run-macos/${fw_name}-disk.img"
kernel="run-macos/${fw_name}-Image-hvf"
python3 tools/macos/prepare-kernel.py "$firmware/Image" "$kernel"
capture=""
if [ "${DM2Q_CAPTURE:-0}" = 1 ]; then
    capture="--display-out run-macos/${fw_name}-frames"
fi
DM2Q_GPU_BACKEND="${DM2Q_GPU_BACKEND:-metal}"
export DM2Q_GPU_BACKEND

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

# Respect explicit caller flags that override the ready hostlinkd snapshot.
explicit_mode=0
for arg in "$@"; do
    case "$arg" in
        --snapshot-load|--adb|--hostlinkd-socket)
            explicit_mode=1
            ;;
    esac
done

snap="run-macos/${fw_name}-ready.snap"
snap_disk="${snap}.disk"
snap_lease="${snap}.lease"
sepolicy="run-macos/${fw_name}-hostlink-sepolicy"
offsets="run-macos/${fw_name}-kernel-offsets.json"
hostlinkd_bin="tools/hostlinkd/bin/hostlinkd-dm2q"

if [ "$fresh" = 0 ] && [ "$no_hostlinkd" = 0 ] && [ "$explicit_mode" = 0 ] &&
   [ -f "$snap" ] && [ -f "$snap_disk" ] && [ -f "$snap_lease" ] &&
   [ -f "$sepolicy" ] && [ -f "$offsets" ] && [ -x "$hostlinkd_bin" ]; then
    # Default to the keybox baked into the snapshot so runtime KeyMint/StrongBox matches /DAK.
    if [ -z "$keybox" ] && [ -f "${snap}.meta.json" ]; then
        baked_keybox="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("keyboxPath",""))' "${snap}.meta.json" 2>/dev/null || true)"
        if [ -n "$baked_keybox" ] && [ -f "$baked_keybox" ]; then
            keybox="$baked_keybox"
        fi
    fi
    keybox="${keybox:-tools/macos/aosp-keybox.xml}"
    # Warn if DM2Q_KEYBOX differs from the keybox baked into the snapshot.
    if [ -f "${snap}.meta.json" ] && [ -f "$keybox" ]; then
        baked_sha="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("keyboxSha256",""))' "${snap}.meta.json" 2>/dev/null || true)"
        cur_sha="$(shasum -a 256 "$keybox" | awk '{print $1}')"
        if [ -n "$baked_sha" ] && [ "$baked_sha" != "$cur_sha" ]; then
            echo "Note: $snap was baked with a different keybox. Re-run 'DM2Q_KEYBOX=$keybox ./tools/setup-hostlinkd.sh' to bake this keybox, or pass --fresh." >&2
        fi
    fi

    mkdir -p -m 700 run-macos/link
    chmod 700 run-macos/link
    cp "$snap_lease" run-macos/link/lease
    chmod 600 run-macos/link/lease
    rm -f run-macos/link/pipe.sock run-macos/link/probe.sock

    cp -c "$snap_disk" "$disk"
    for sc in .k250a .hwvault .efs-overlay; do
        if [ -f "${snap_disk}${sc}" ]; then
            cp -c "${snap_disk}${sc}" "${disk}${sc}"
        else
            rm -f "${disk}${sc}"
        fi
    done

    hl_addr="${DM2Q_HOSTLINKD_ADDR:-127.0.0.1:15555}"
    hl_log="run-macos/${fw_name}-hostlinkd.log"
    hostlinkd_pid=""
    emu_pid=""
    cleanup() {
        trap - EXIT INT TERM
        if [ -n "$emu_pid" ]; then kill "$emu_pid" 2>/dev/null || true; fi
        if [ -n "$hostlinkd_pid" ]; then kill "$hostlinkd_pid" 2>/dev/null || true; fi
        wait 2>/dev/null || true
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    "$hostlinkd_bin" \
        --listen "$hl_addr" \
        --pipe-socket "$PWD/run-macos/link/pipe.sock" \
        --lease-file "$PWD/run-macos/link/lease" \
        --probe-listen "$PWD/run-macos/link/probe.sock" \
        >"$hl_log" 2>&1 &
    hostlinkd_pid=$!
    echo "hostlinkd listening on $hl_addr (USB debugging OFF; pass --fresh for a cold boot)"

    build-macos/dm2q-emu --backend hvf --display window --samsung-rkp --arm32 --cores 8 \
        --kernel "$kernel" --dtb "$firmware/dtb-dm2q.dtb" \
        --initrd "$firmware/ramdisk.cpio" --disk "$disk" --keybox "$keybox" \
        --append "$cmdline" \
        --snapshot-load "$snap" \
        --hostlinkd-socket "$PWD/run-macos/link/pipe.sock" \
        --no-emulator-announce \
        --sepolicy-ram "$sepolicy" \
        --sepolicy-profile "$offsets" \
        --control-socket "run-macos/${fw_name}.sock" \
        $capture "$@" &
    emu_pid=$!
    wait "$emu_pid"
    exit $?
fi

keybox="${keybox:-tools/macos/aosp-keybox.xml}"
if [ ! -f "$disk" ]; then
    cp -c "$firmware/disk.img" "$disk"
fi
exec build-macos/dm2q-emu --backend hvf --display window --samsung-rkp --arm32 --cores 8 \
    --kernel "$kernel" --dtb "$firmware/dtb-dm2q.dtb" \
    --initrd "$firmware/ramdisk.cpio" --disk "$disk" --keybox "$keybox" \
    --append "$cmdline" \
    --control-socket "run-macos/${fw_name}.sock" \
    $capture "$@"
