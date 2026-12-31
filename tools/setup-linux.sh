#!/usr/bin/env bash
# One-command Linux x86_64 setup: downloads official Samsung Galaxy S23+ (SM-S916B)
# stock firmware via samloader-rs v3.0.0, prepares boot-inputs/stock, builds the
# self-hosted Docker image, and makes the ready snapshot (home screen, hostlinkd on
# 127.0.0.1:15555, USB debugging off) that `docker compose up -d` restores.
set -euo pipefail

SAMLOADER_VERSION="3.0.0"
SAMLOADER_URL="https://github.com/topjohnwu/samloader-rs/releases/download/${SAMLOADER_VERSION}/samloader-v${SAMLOADER_VERSION}-linux-x86_64.zip"

MODEL="${MODEL:-SM-S916B}"
REGION="${REGION:-EUX}"
OUT_DIR="${OUT_DIR:-boot-inputs/stock}"
FIRMWARE_ZIP="${FIRMWARE_ZIP:-}"
KEYBOX="${DM2Q_KEYBOX:-}"
SETUP_HOSTLINKD=1
REBAKE=0
DISCARD_FRESH=()

usage() {
    cat <<'EOF'
Usage: ./tools/setup-linux.sh [options]

Options:
  --firmware PATH   Use an existing stock SM-S916B firmware .zip instead of downloading
  --model MODEL     Samsung model code (default: SM-S916B)
  --region REGION   Samsung CSC region code (default: EUX)
  --out DIR         Output directory for boot inputs (default: boot-inputs/stock)
  --keybox PATH     Attestation keybox XML to bake into the ready snapshot
  --no-hostlinkd    Do not make or use the ready snapshot; boot from disk with USB adb only
  --rebake          Make the ready snapshot again even if it fits the firmware and keybox
  --discard-fresh   When the snapshot is made again, delete the DM2Q_FRESH=1 phone that depends on it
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
        --rebake)
            REBAKE=1
            shift
            ;;
        --discard-fresh)
            DISCARD_FRESH=(--discard-fresh)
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

# Relative paths are the caller's, not the checkout's.
[ -z "${KEYBOX}" ] || KEYBOX="$(realpath -m -- "${KEYBOX}")"
[ -z "${FIRMWARE_ZIP}" ] || FIRMWARE_ZIP="$(realpath -m -- "${FIRMWARE_ZIP}")"
cd "${REPO_ROOT}"

if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
    echo "Error: setup-linux.sh requires Linux x86_64." >&2
    exit 1
fi

MISSING_CMDS=()
for cmd in curl unzip python3 lz4 docker adb; do
    command -v "${cmd}" >/dev/null 2>&1 || MISSING_CMDS+=("${cmd}")
done
if [ "${#MISSING_CMDS[@]}" -gt 0 ]; then
    echo "Error: missing required commands: ${MISSING_CMDS[*]}" >&2
    echo "Install them (e.g. on Ubuntu/Debian: sudo apt-get install -y curl unzip python3 lz4 docker.io docker-compose-v2 adb) and re-run." >&2
    exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
    echo "Error: 'docker compose' (v2) is missing. Install the plugin (Ubuntu: docker-compose-v2, Docker's own packages: docker-compose-plugin)." >&2
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Error: this user cannot reach the Docker daemon. Start it, or run 'sudo usermod -aG docker \$USER' and log in again." >&2
    exit 1
fi

# The files in ./exchange belong to whoever runs this, also through sudo. Docker would create the directory as root.
RUN_UID="${DM2Q_UID:-${SUDO_UID:-$(id -u)}}"
RUN_GID="${DM2Q_GID:-${SUDO_GID:-$(id -g)}}"
mkdir -p exchange
if [ "$(stat -c %u exchange)" != "${RUN_UID}" ] && ! chown "${RUN_UID}:${RUN_GID}" exchange 2>/dev/null; then
    echo "Error: ./exchange belongs to another user. Run: sudo chown ${RUN_UID}:${RUN_GID} exchange" >&2
    exit 1
fi

KEYBOX="${KEYBOX:-${REPO_ROOT}/tools/macos/aosp-keybox.xml}"
if [ ! -f "${KEYBOX}" ]; then
    echo "Error: keybox not found: ${KEYBOX}" >&2
    exit 1
fi

# docker compose reads .env by itself. Other lines in it stay.
set_env() {
    touch .env
    grep -v "^$1=" .env > .env.partial || true
    printf "%s='%s'\n" "$1" "$2" >> .env.partial
    mv .env.partial .env
    export "$1=$2"
}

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
            echo "==> Downloading samloader v${SAMLOADER_VERSION} (Linux x86_64)..."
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

set_env DM2Q_UID "${RUN_UID}"
set_env DM2Q_GID "${RUN_GID}"
set_env DM2Q_KEYBOX "${KEYBOX}"
set_env FIRMWARE_DIR "$(realpath -- "${OUT_DIR}")"
if [ "${SETUP_HOSTLINKD}" = 1 ]; then set_env DM2Q_HOSTLINKD auto; else set_env DM2Q_HOSTLINKD 0; fi

echo "==> Building Docker image (dm2q-emu)..."
docker compose build

in_image() {
    docker compose run --rm -T --no-deps dm2q python3 /opt/dm2q/tools/bootstrap-hostlinkd.py "$@" \
        --backend x86-jit --name stock --firmware /firmware --keybox /run/dm2q-keybox.xml </dev/null
}
if [ "${SETUP_HOSTLINKD}" = 1 ]; then
    CHECK=0
    REASON="$(in_image check)" || CHECK=$?
    if [ "${CHECK}" = 0 ] && [ "${REBAKE}" = 0 ]; then
        echo "==> The ready snapshot already fits this firmware and keybox; not making it again."
    else
        case "${CHECK}" in
            0) echo "==> Making the ready snapshot again." ;;
            3|4|5) echo "==> Making the ready snapshot (${REASON##*$'\n'})." ;;
            *) echo "Error: could not look for a ready snapshot: ${REASON}" >&2; exit 1 ;;
        esac
        echo "    This boots Android twice on a translated CPU and takes a while; it is needed once."
        docker compose stop dm2q
        in_image setup ${DISCARD_FRESH[@]+"${DISCARD_FRESH[@]}"}
    fi
fi

echo ""
echo "Setup complete."
echo "Next:"
echo "  (cd tools/cli && npm ci && npm run build && npm link) && virtual connect"
echo "  docker compose up -d      # then http://localhost:8080"
echo ""
echo "For virtual and its MCP server, from any directory:"
echo "  export DM2Q_CONTROL_SOCKET=127.0.0.1:${CONTROL_PORT:-7555}"
echo "  export DM2Q_SHARED_DIR=${REPO_ROOT}/exchange:/exchange"
