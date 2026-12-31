#!/usr/bin/env bash
set -euo pipefail

# Build the two hostlinkd binaries:
#   <out_dir>/hostlinkd-dm2q        for this machine: ADB on a private TCP port or Unix socket <-> dm2q-emu --hostlinkd-socket
#   <out_dir>/hostlinkd-dm2q-guest  static linux/arm64, for the guest: /dev/ttyHS2 <-> shell, sync and port forwarding

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/bin}"
mkdir -p "$OUT_DIR"

export PATH="/opt/homebrew/bin:$PATH"
export GOTOOLCHAIN=local
export CGO_ENABLED=0

if ! go version >/dev/null 2>&1; then
    echo "error: Go compiler (1.22+) not found on PATH" >&2
    exit 1
fi

if [[ -z "${GOCACHE:-}" && -z "${XDG_CACHE_HOME:-}" && -z "${HOME:-}" ]]; then
    build_tmp=$(mktemp -d "${TMPDIR:-/tmp}/hostlinkd-dm2q-build.XXXXXXXX")
    trap 'rm -rf -- "$build_tmp"' EXIT
    mkdir -m 700 "$build_tmp/cache" "$build_tmp/tmp"
    export GOCACHE="$build_tmp/cache"
    export GOTMPDIR="${GOTMPDIR:-$build_tmp/tmp}"
fi

cd "$SCRIPT_DIR"

GUEST_BIN="$OUT_DIR/hostlinkd-dm2q-guest"
HOST_BIN="$OUT_DIR/hostlinkd-dm2q"

HOST_OS="${HOSTLINKD_HOST_OS:-$(go env GOOS)}"
HOST_ARCH="${HOSTLINKD_HOST_ARCH:-$(go env GOARCH)}"

echo "[build-dm2q] Building static linux/arm64 guest daemon -> $GUEST_BIN"
GOOS=linux GOARCH=arm64 go build \
    -tags hl_dm2q_guest \
    -trimpath \
    -ldflags='-s -w -buildid=' \
    -o "$GUEST_BIN" .

echo "[build-dm2q] Building ${HOST_OS}/${HOST_ARCH} host daemon -> $HOST_BIN"
GOOS="$HOST_OS" GOARCH="$HOST_ARCH" go build \
    -trimpath \
    -ldflags='-s -w -buildid=' \
    -o "$HOST_BIN" .

chmod 755 "$GUEST_BIN" "$HOST_BIN"
shasum -a 256 "$GUEST_BIN" "$HOST_BIN"
file "$GUEST_BIN" "$HOST_BIN"
