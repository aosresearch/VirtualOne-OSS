#!/usr/bin/env bash
# Downloads the detector APKs of the README's benchmark table, starts the phone if needed, and installs them.
# It opens no app and accepts nothing on your behalf. Works on macOS (Apple Silicon) and Linux x86_64 (Docker).
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: ./tools/run-validation-suite.sh [options]

Downloads six open-source detector APKs, starts the phone if it is not running, and installs them.
You then open the apps yourself at http://localhost:8080.

Options:
  --download-only    Only download the APKs into .cache/validator-apks/
  --no-boot          Do not start the phone, use the one that is running
  --serial SERIAL    adb serial (default: $DM2Q_ADB_SERIAL, auto-detects hostlinkd 127.0.0.1:15555, else 127.0.0.1:5555)
  --keybox PATH      Attestation keybox for a phone that this script starts (sets DM2Q_KEYBOX)
  -h, --help         Show this help

Environment: DM2Q_ADB_SERIAL, DM2Q_KEYBOX, DM2Q_ADB (path of adb), VIEWER_PORT (Docker)
USAGE
}

say() { printf '==> %s\n' "$*"; }
fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
wrong_use() { printf 'Error: %s\n\n' "$*" >&2; usage >&2; exit 2; }

BOOT_TIMEOUT=240
SERIAL_EXPLICIT=0
SERIAL="${DM2Q_ADB_SERIAL:-}"
if [ -n "$SERIAL" ]; then SERIAL_EXPLICIT=1; else SERIAL="127.0.0.1:5555"; fi
KEYBOX="${DM2Q_KEYBOX:-}"
download_only=0
boot=1
while [ $# -gt 0 ]; do
    case "$1" in
        --download-only) download_only=1 ;;
        --no-boot) boot=0 ;;
        --serial) [ -n "${2:-}" ] || wrong_use "--serial needs a value"; SERIAL="$2"; SERIAL_EXPLICIT=1; shift ;;
        --keybox) [ -n "${2:-}" ] || wrong_use "--keybox needs a path"; KEYBOX="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) wrong_use "unknown option: $1" ;;
    esac
    shift
done
case "$SERIAL" in -*) wrong_use "that is not an adb serial: $SERIAL" ;; esac

# The launchers change the directory, so the path has to be absolute.
if [ -n "$KEYBOX" ]; then
    [ -f "$KEYBOX" ] && [ -r "$KEYBOX" ] || fail "cannot read the keybox $KEYBOX"
    DM2Q_KEYBOX="$(cd "$(dirname "$KEYBOX")" && pwd)/$(basename "$KEYBOX")"
    export DM2Q_KEYBOX
fi
cd "$(dirname "$0")/.."

# ------------------------------------------------------------------ APKs

NAMES=("Native Detector v7.7.0" "Android Device Trust v1.1.0" "KeyAttestation v2.0.4" "Kknd Root Detector v3.3" "Duck Detector nightly-2026-12-30" "VD-Infos v2.31")
URLS=(
    "https://github.com/reveny/Android-Native-Root-Detector/releases/download/v7.7.0/native-root-detector-v7.7.0.apk"
    "https://github.com/reveny/Android-Device-Trust/releases/download/v1.1.0/device-check-v1.1.0.apk"
    "https://github.com/VisionR1/KeyAttestation/releases/download/v2.0.4%28264%29-Fork/KeyAttestation-v2.0.4-Vision.apk"
    "https://github.com/juanma0511/kknd-Root-Detector/releases/download/3.3/RootDetector-3.3-arm64-v8a-release.apk"
    "https://github.com/eltavine/Duck-Detector-Refactoring/releases/download/nightly-2026-12-30-2c38fc8b/Duck.Detector-nightly-2026-12-30-2c38fc8b.apk"
    "https://github.com/VD171/VD-Infos/releases/download/v2.31/VDInfos-v2.31-SDK_35-release.apk"
)
APK_DIR=.cache/validator-apks
apk_path() { printf '%s/%s' "$APK_DIR" "${URLS[$1]##*/}"; }

# An APK is a ZIP file. This catches an error page that was saved as one.
is_apk() { [ -f "$1" ] && [ "$(head -c 2 "$1")" = PK ]; }

download() { # index
    local target part
    target="$(apk_path "$1")"
    part="$target.part.$$"
    if is_apk "$target"; then echo "  cached      ${NAMES[$1]}"; return 0; fi
    # The name of the file appears only when it is complete.
    if curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --connect-timeout 20 --retry 3 --output "$part" "${URLS[$1]}" && is_apk "$part"; then
        mv -f "$part" "$target"
        echo "  downloaded  ${NAMES[$1]}"
    else
        rm -f "$part"
        echo "  FAILED      ${NAMES[$1]}: ${URLS[$1]}" >&2
        return 1
    fi
}

command -v curl >/dev/null || fail "curl was not found"
mkdir -p "$APK_DIR"
say "Detector APKs in $APK_DIR"
jobs=()
for index in "${!URLS[@]}"; do download "$index" & jobs+=("$!"); done
failed=0
for job in "${jobs[@]}"; do wait "$job" || failed=1; done
[ "$failed" = 0 ] || fail "not every APK could be downloaded. Run this again: finished files are kept."
[ "$download_only" = 0 ] || exit 0

# ------------------------------------------------------------------ phone

ADB="${DM2Q_ADB:-}"
if [ -z "$ADB" ]; then
    for candidate in "$(command -v adb || true)" "${ANDROID_HOME:-}/platform-tools/adb" "${HOME:-}/Library/Android/sdk/platform-tools/adb" "${HOME:-}/Android/Sdk/platform-tools/adb"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ]; then ADB="$candidate"; break; fi
    done
fi
[ -n "$ADB" ] || fail "adb was not found. Install the Android platform tools, or set DM2Q_ADB."

tcp_listening() { # host port
    python3 -c 'import socket,sys; s=socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex((sys.argv[1], int(sys.argv[2]))) == 0 else 1)' "$1" "$2" 2>/dev/null
}
resolve_serial() {
    if [ "$SERIAL_EXPLICIT" = 0 ]; then
        local hl="${DM2Q_HOSTLINKD_ADDR:-127.0.0.1:15555}"
        local hl_host="${hl%:*}"
        local hl_port="${hl##*:}"
        if tcp_listening "$hl_host" "$hl_port"; then
            SERIAL="$hl"
        else
            SERIAL="127.0.0.1:5555"
        fi
    fi
}
phone() { "$ADB" -s "$SERIAL" "$@" </dev/null; }
adb_state() { # device, offline, unauthorized or missing
    local answer
    case "$SERIAL" in *:*) "$ADB" connect "$SERIAL" >/dev/null 2>&1 </dev/null || true ;; esac
    answer="$(phone get-state 2>&1 || true)"
    case "$answer" in
        *unauthorized*) echo unauthorized ;;
        *offline*) echo offline ;;
        device*) echo device ;;
        *) echo missing ;;
    esac
}
USB_DEBUGGING="Run ./tools/setup-hostlinkd.sh once for automatic stealth hostlinkd (zero USB debugging), or turn on USB debugging in developer options and run this again with --no-boot."

system="$(uname -s)"
viewer="http://localhost:8080"
[ "$system" != Linux ] || viewer="http://localhost:${VIEWER_PORT:-8080}"
launcher=
log=run-macos/validation-suite.log
resolve_serial
state="$(adb_state)"

if [ "$state" != missing ]; then
    say "A phone is already running at $SERIAL"
    [ -z "$KEYBOX" ] || echo "    The keybox has no effect on it. Stop the phone and run this again to use the keybox."
elif [ "$boot" = 0 ]; then
    fail "adb cannot reach a phone at $SERIAL. Start it, or run this without --no-boot. $USB_DEBUGGING"
elif [ "$system" = Darwin ]; then
    if pgrep -f 'build-macos/dm2q-emu' >/dev/null; then
        # A second one would write to the same disk.
        say "The emulator is already running, waiting for its adb"
        [ -z "$KEYBOX" ] || echo "    The keybox has no effect on it. Stop the phone and run this again to use the keybox."
    else
        [ "$(uname -m)" = arm64 ] || fail "the emulator needs a Mac with Apple Silicon"
        say "Starting the phone (log: $log)"
        mkdir -p run-macos
        nohup ./tools/macos/run-with-viewer.sh >"$log" 2>&1 </dev/null &
        launcher=$!
    fi
elif [ "$system" = Linux ]; then
    [ "$(uname -m)" = x86_64 ] || fail "the Docker image is for x86_64"
    command -v docker >/dev/null || fail "docker was not found"
    say "Starting the phone with docker compose"
    docker compose up -d
else
    fail "this system is not supported: $system"
fi

say "Waiting for Android (up to $BOOT_TIMEOUT s)"
deadline=$((SECONDS + BOOT_TIMEOUT))
asked=0
while :; do
    resolve_serial
    state="$(adb_state)"
    if [ "$state" = device ] && [ "$(phone shell getprop sys.boot_completed 2>/dev/null | tr -d '\r\n' || true)" = 1 ]; then break; fi
    if [ "$state" = unauthorized ] && [ "$asked" = 0 ]; then
        echo "    Allow USB debugging for this computer on the screen of the phone: $viewer"
        asked=1
    fi
    if [ -n "$launcher" ] && ! kill -0 "$launcher" 2>/dev/null; then
        tail -n 15 "$log" >&2 || true
        fail "the phone did not start"
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
        [ "$state" = device ] || fail "adb cannot reach the phone at $SERIAL ($state) after $BOOT_TIMEOUT s. If its screen at $viewer works: $USB_DEBUGGING"
        fail "Android has not finished booting after $BOOT_TIMEOUT s. Run this again with --no-boot when it has."
    fi
    sleep 2
done

# ------------------------------------------------------------------ install

say "Installing. If Android asks something, answer it at $viewer"
results=()
failed=0
for index in "${!URLS[@]}"; do
    if output="$(phone install -r "$(apk_path "$index")" 2>&1)" && [[ "$output" == *Success* ]]; then
        results+=("installed  ${NAMES[$index]}")
    else
        results+=("FAILED     ${NAMES[$index]}: $(printf '%s' "$output" | tail -n 1)")
        failed=$((failed + 1))
    fi
    echo "  ${results[$index]}"
done

phone shell input keyevent KEYCODE_WAKEUP >/dev/null 2>&1 || echo "    The screen could not be woken" >&2
phone shell wm dismiss-keyguard >/dev/null 2>&1 || echo "    The lock screen could not be dismissed" >&2

echo
say "$((${#URLS[@]} - failed)) of ${#URLS[@]} detector apps are installed on $SERIAL"
printf '  %s\n' "${results[@]}"
echo
echo "Open the phone at $viewer and start each app yourself."
[ -z "$launcher" ] || echo "The phone keeps running. Stop it with: kill $launcher"
[ "$failed" = 0 ]
