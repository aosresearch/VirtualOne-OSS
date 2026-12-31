#!/usr/bin/env bash
# One-shot stealth hostlinkd setup for macOS Apple Silicon (HVF).
# Builds hostlinkd binaries if needed, runs the clean 2-phase zero-cold-boot-prop
# bootstrap, and saves run-macos/<fw>-ready.snap so every launch comes up in ~1-2 s
# with hostlinkd ready on 127.0.0.1:15555 and USB debugging completely OFF.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "Error: setup-hostlinkd.sh requires macOS on Apple Silicon (arm64)." >&2
    exit 1
fi

if pgrep -f 'build-macos/dm2q-emu' >/dev/null 2>&1; then
    echo "Error: dm2q-emu is currently running. Stop it first before running setup-hostlinkd.sh." >&2
    exit 1
fi

if [ ! -x build-macos/dm2q-emu ]; then
    echo "==> Building build-macos/dm2q-emu..."
    sh tools/macos/build.sh
fi

if [ ! -x tools/hostlinkd/bin/hostlinkd-dm2q ] || [ ! -x tools/hostlinkd/bin/hostlinkd-dm2q-guest ]; then
    if ! command -v go >/dev/null 2>&1; then
        echo "Error: Go 1.22+ is required to build hostlinkd (install with: brew install go)." >&2
        exit 1
    fi
    echo "==> Building hostlinkd binaries..."
    ./tools/hostlinkd/build-dm2q.sh
fi

exec python3 tools/bootstrap-hostlinkd.py setup "$@"
