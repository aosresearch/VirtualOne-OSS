#!/usr/bin/env bash
# One-command macOS Apple Silicon setup: installs build deps, downloads official
# Samsung Galaxy S23+ (SM-S916B) stock firmware via samloader-rs v3.0.0, prepares
# boot-inputs/stock, and compiles + signs build-macos/dm2q-emu.
set -euo pipefail

SAMLOADER_VERSION="3.0.0"
SAMLOADER_URL="https://github.com/topjohnwu/samloader-rs/releases/download/${SAMLOADER_VERSION}/samloader-v${SAMLOADER_VERSION}-macos-universal.zip"

MODEL="${MODEL:-SM-S916B}"
REGION="${REGION:-EUX}"
OUT_DIR="${OUT_DIR:-boot-inputs/stock}"
FIRMWARE_ZIP="${FIRMWARE_ZIP:-}"
KEYBOX="${DM2Q_KEYBOX:-tools/macos/aosp-keybox.xml}"
SETUP_HOSTLINKD=1

usage() {
    cat <<'EOF'
Usage: ./tools/setup-macos.sh [options]

Options:
  --firmware PATH   Use an existing stock SM-S916B firmware .zip instead of downloading
  --model MODEL     Samsung model code (default: SM-S916B)
  --region REGION   Samsung CSC region code (default: EUX)
  --out DIR         Output directory for boot inputs (default: boot-inputs/stock)
  --keybox PATH     Attestation keybox XML to bake into the ready snapshot
  --no-hostlinkd    Skip the automated stealth hostlinkd snapshot bootstrap
  -h, --help        Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --firmware)
            FIRMWARE_ZIP="${2:?--firmware requires a path}"
            shift 2
            ;;
        --model)
            MODEL="${2:?--model requires a value}"
            shift 2
            ;;
        --region)
            REGION="${2:?--region requires a value}"
            shift 2
            ;;
        --out)
            OUT_DIR="${2:?--out requires a directory}"
            shift 2
            ;;
        --keybox)
            KEYBOX="${2:?--keybox requires a path}"
            shift 2
            ;;
        --no-hostlinkd)
            SETUP_HOSTLINKD=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "Error: setup-macos.sh requires macOS on Apple Silicon (arm64)." >&2
    exit 1
fi

MACOS_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
if [ "${MACOS_MAJOR}" -lt 26 ]; then
    echo "Warning: macOS ${MACOS_MAJOR} detected. The project builds and passes tests, but booting a phone requires macOS 26+ (4 KB Hypervisor.framework page granule)." >&2
fi

if ! command -v brew >/dev/null 2>&1; then
    echo "Error: Homebrew is required (https://brew.sh)." >&2
    exit 1
fi

MISSING_BREW=()
command -v cmake >/dev/null 2>&1 || MISSING_BREW+=("cmake")
command -v ninja >/dev/null 2>&1 || MISSING_BREW+=("ninja")
command -v lz4 >/dev/null 2>&1 || MISSING_BREW+=("lz4")
if [ "${SETUP_HOSTLINKD}" = 1 ]; then
    command -v go >/dev/null 2>&1 || MISSING_BREW+=("go")
fi
if [ "${#MISSING_BREW[@]}" -gt 0 ]; then
    echo "==> Installing Homebrew dependencies: ${MISSING_BREW[*]}"
    brew install "${MISSING_BREW[@]}"
fi
if ! command -v adb >/dev/null 2>&1 && [ ! -x "${HOME}/Library/Android/sdk/platform-tools/adb" ]; then
    echo "==> Installing Android platform tools (adb)..."
    brew install --cask android-platform-tools
fi

boot_inputs_ready() {
    local f
    for f in Image dtb-dm2q.dtb ramdisk.cpio disk.img cmdline; do
        [ -f "${OUT_DIR}/${f}" ] || return 1
    done
    return 0
}

TMP_DIR=""
cleanup() {
    if [ -n "${TMP_DIR}" ] && [ -d "${TMP_DIR}" ]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

if boot_inputs_ready; then
    echo "==> Boot inputs already present in ${OUT_DIR}; skipping firmware download/unpack."
else
    if [ -z "${FIRMWARE_ZIP}" ]; then
        SAMLOADER_BIN="${REPO_ROOT}/.cache/bin/samloader"
        if [ ! -x "${SAMLOADER_BIN}" ]; then
            echo "==> Downloading samloader v${SAMLOADER_VERSION} (macOS universal)..."
            mkdir -p "${REPO_ROOT}/.cache/bin"
            TMP_DIR="$(mktemp -d)"
            curl -fL --retry 3 "${SAMLOADER_URL}" -o "${TMP_DIR}/samloader.zip"
            unzip -qo "${TMP_DIR}/samloader.zip" -d "${TMP_DIR}/extract"
            mv "${TMP_DIR}/extract/samloader" "${SAMLOADER_BIN}"
            chmod +x "${SAMLOADER_BIN}"
        fi

        mkdir -p "${REPO_ROOT}/.cache/firmware"
        FIRMWARE_ZIP="${REPO_ROOT}/.cache/firmware/${MODEL}-${REGION}.zip"
        if [ ! -f "${FIRMWARE_ZIP}" ]; then
            echo "==> Downloading official ${MODEL} (${REGION}) stock firmware..."
            "${SAMLOADER_BIN}" download -m "${MODEL}" -r "${REGION}" --no-extract -o "${FIRMWARE_ZIP}"
        else
            echo "==> Reusing cached firmware archive: ${FIRMWARE_ZIP}"
        fi
    fi

    if [ ! -f "${FIRMWARE_ZIP}" ]; then
        echo "Error: firmware archive not found: ${FIRMWARE_ZIP}" >&2
        exit 1
    fi

    echo "==> Preparing boot inputs in ${OUT_DIR}..."
    python3 tools/build-firmware.py "${FIRMWARE_ZIP}" "${OUT_DIR}"
fi

echo "==> Building and signing dm2q-emu for macOS Apple Silicon..."
sh tools/macos/build.sh

if [ "${SETUP_HOSTLINKD}" = 1 ] && [ "${MACOS_MAJOR}" -ge 26 ]; then
    SNAP_FILE="run-macos/$(basename "${OUT_DIR}")-ready.snap"
    NEED_BAKE=1
    if [ -f "${SNAP_FILE}" ] && [ -f "${SNAP_FILE}.lease" ] && [ -f "${SNAP_FILE}.disk" ]; then
        NEED_BAKE=0
        if [ -f "${KEYBOX}" ] && [ -f "${SNAP_FILE}.meta.json" ]; then
            BAKED_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("keyboxSha256",""))' "${SNAP_FILE}.meta.json" 2>/dev/null || true)"
            CUR_SHA="$(shasum -a 256 "${KEYBOX}" | awk '{print $1}')"
            if [ -n "${CUR_SHA}" ] && [ "${BAKED_SHA}" != "${CUR_SHA}" ]; then
                echo "==> Keybox changed; re-baking ready hostlinkd snapshot with ${KEYBOX}..."
                NEED_BAKE=1
            fi
        fi
    fi
    if [ "${NEED_BAKE}" = 0 ]; then
        echo "==> Ready hostlinkd snapshot already present at ${SNAP_FILE} (matching keybox); skipping bootstrap."
        echo "    Re-run ./tools/setup-hostlinkd.sh anytime to re-bake."
    else
        echo "==> Bootstrapping stealth hostlinkd + clean golden snapshot (zero USB debugging needed)..."
        ./tools/setup-hostlinkd.sh --firmware "${OUT_DIR}" --keybox "${KEYBOX}"
    fi
fi

echo ""
echo "Setup complete."
echo "Next:"
echo "  (cd tools/cli && npm ci && npm run build && npm link) && virtual connect"
echo "  ./tools/macos/run-with-viewer.sh"
