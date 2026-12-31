#!/bin/sh
# Fails if a tracked file contains firmware/binary blobs, private keys, or unapproved tracing references.
# Optional private CI denylist regex may be passed via RELEASE_DENYLIST (never stored in the public repo).
set -eu
cd "$(dirname "$0")/.."
status=0

report() { # exit status of a grep that must find nothing, and what it looked for
    case "$1" in
        0) echo "FAILED: $2" >&2; status=1 ;;
        1) echo "ok: $2" ;;
        *) echo "FAILED: the search for $2 did not run" >&2; status=1 ;;
    esac
}

if [ -n "${RELEASE_DENYLIST:-}" ]; then
    found=0
    git grep -nIiE -e "$RELEASE_DENYLIST" -- . || found=$?
    report "$found" "names from RELEASE_DENYLIST in file contents"

    found=0
    git ls-files | grep -iE -e "$RELEASE_DENYLIST" || found=$?
    report "$found" "names from RELEASE_DENYLIST in file names"
fi

# The CLI answers these names with "unavailable in the self-hosted edition", and README/CLI docs describe the hosted comparison. Nothing else may use them.
found=0
git grep -nIiE 'deep_?trace' -- . ':!tools/cli' ':!docs/CLI_AND_MCP.md' ':!README.md' ':!tools/audit-release.sh' || found=$?
report "$found" "tracing code outside the CLI's stubs"

# Firmware, disks, binaries and key files.
found=0
git ls-files | grep -iE '\.(img|bin|elf|mbn|mdt|ko|so|dtb|dtbo|cpio|lz4|zip|tar|md5|snap|ram|apk|pem|key)$' || found=$?
report "$found" "firmware, binaries or keys"

# Private keys in tracked files (AOSP public software test keybox excluded).
found=0
git grep -nI -E 'BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY' -- . ':!tools/macos/aosp-keybox.xml' || found=$?
report "$found" "private key material in tracked files"

exit "$status"
