#!/bin/sh
# Starts the emulator as run-stock.sh does, and its screen on http://localhost:8080 as well.
#   sh tools/macos/run-with-viewer.sh [--docker] [--firmware DIR] [emulator options]
# --docker runs the web page in a container (docker compose) and only the bridge to it on this Mac.
set -eu
cd "$(dirname "$0")/../.."
docker=0
if [ "${1:-}" = "--docker" ]; then
    docker=1
    shift
fi
firmware=boot-inputs/stock
if [ "${1:-}" = "--firmware" ]; then
    firmware="${2:?--firmware needs a directory}"
    shift 2
fi
socket="run-macos/$(basename "$firmware").sock"

emulator=
viewer=
finish() {
    trap - EXIT INT TERM
    for process in $viewer $emulator; do kill "$process" 2>/dev/null || true; done
    if [ "$docker" = 1 ]; then docker compose -f docker-compose.macos.yml down || true; fi
    wait
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "$docker" = 1 ]; then
    docker compose -f docker-compose.macos.yml up --build --detach
    python3 tools/viewer/viewer.py --socket "$socket" --bridge &
else
    python3 tools/viewer/viewer.py --socket "$socket" &
fi
viewer=$!
sh tools/macos/run-stock.sh --firmware "$firmware" "$@" &
emulator=$!
wait "$emulator"
