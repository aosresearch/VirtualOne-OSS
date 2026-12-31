![aos research builds agentic tools for mobile security.](docs/assets/aos-hero.png)

# VirtualOne-OSS

Run unmodified Samsung Galaxy S23+ stock firmware on Linux `x86_64` and macOS containers, with locked verified boot, a live browser viewer, ADB-free `hostlinkd` control, local snapshots, and CLI + MCP integration for AI coding agents.

*(A Linux `x86_64` and macOS proof of concept inspired by Reveny's [Samsung-Phone-Emulator](https://github.com/reveny/Samsung-Phone-Emulator).)*

Support & community: **[t.me/aosresearch](https://t.me/aosresearch)**

## Quickstart

### macOS (Apple Silicon)

Requires Apple Silicon, 16 GB RAM, Homebrew, Node 22+, and macOS 26+ (for 4 KB Hypervisor.framework pages).

1. **Setup** — downloads dependencies and stock `SM-S916B` firmware, builds `dm2q-emu` + `hostlinkd`, and prepares a ready snapshot:
   ```sh
   ./tools/setup-macos.sh
   # Optional: bake your own authorized attestation keybox
   ./tools/setup-macos.sh --keybox /path/to/your-keybox.xml
   ```
2. **Install the CLI and connect MCP to your coding agents:**
   ```sh
   (cd tools/cli && npm ci && npm run build && npm link) && virtual connect
   ```
3. **Launch the phone** (Mac window + browser viewer at `http://localhost:8080`, or run `virtual start`):
   ```sh
   ./tools/macos/run-with-viewer.sh
   ```
   > **Window controls:** Full keyboard typing and **`Cmd+V`** paste pass straight through to Android (in both the Mac window and `http://localhost:8080`). Press **`Ctrl+Option+P`** for Power (hold for the power menu; wakes a sleeping screen), **`Ctrl+Option+Up` / `Down`** for volume, and **`Ctrl+Option+H` / `B`** for Home / Back. Pass `--fresh` to bypass the snapshot and cold-boot from disk.

### Linux (`x86_64`)

Requires 16 GB RAM, Docker, Node 22+, and SSE4.2 / AES-NI / PCLMULQDQ (no KVM required).

1. **Setup** — downloads stock `SM-S916B` firmware, builds the container, and prepares a ready snapshot (home screen, `hostlinkd`, USB debugging off):
   ```sh
   ./tools/setup-linux.sh
   # Optional: bake your own authorized attestation keybox
   ./tools/setup-linux.sh --keybox /path/to/your-keybox.xml
   ```
2. **Install the CLI and connect MCP to your coding agents:**
   ```sh
   (cd tools/cli && npm ci && npm run build && npm link) && virtual connect
   ```
3. **Launch the phone** (`http://localhost:8080`, `hostlinkd` ADB on `127.0.0.1:15555`, control on `127.0.0.1:7555`):
   ```sh
   docker compose up -d
   ```
   Each start restores the snapshot. For a phone that keeps its changes, cold-boot from disk with `DM2Q_FRESH=1 docker compose up -d`.

> **Notes:** Already have a stock `SM-S916B` firmware `.zip`? Pass `--firmware PATH/TO/FIRMWARE.zip` to either setup script. For how automatic stealth `hostlinkd` boot works (why USB debugging stays off with zero cold-boot debug props) and **manual setup fallback instructions**, see [docs/STEALTH_HOSTLINKD.md](docs/STEALTH_HOSTLINKD.md). Also see [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md), [docs/CLI_AND_MCP.md](docs/CLI_AND_MCP.md), and [tools/cli/SKILL.md](tools/cli/SKILL.md).

## Zero Setup

Want cloud-hosted phones without downloading firmware, building containers, or managing hardware?

| Capability | Self-Hosted (`VirtualOne-OSS`) | Hosted Virtual One (v2.1) |
| --- | :---: | :---: |
| **Unmodified stock Android firmware** | ✅ | ✅ |
| **CLI + MCP server for AI coding agents** | ✅ | ✅ |
| **ADB-free `hostlinkd` control & live browser viewer** | ✅ | ✅ |
| **Zero setup — spin up parallel isolated fleets in seconds** | ❌ | ✅ |
| **8 Android device configurations on demand** | ❌ *(1 local device)* | ✅ |
| **Full-stack hardware parity & hardware-calibrated graphics** | ❌ | ✅ |
| **DeepTrace observability (syscalls, IPC, control flow, coverage, RAM dumps)** | ❌ | ✅ |
| **Zero-MITM TLS decryption & live request modification** | ❌ | ✅ |
| **Stealth in-memory instrumentation without resigning APKs** | ❌ | ✅ |
| **Sub-2s cloud checkpoints, instant rewind & parallel state branching** | ❌ *(local snapshots)* | ✅ |
| **Full cellular, Wi-Fi, Bluetooth, NFC & SMS carrier simulation** | ❌ | ✅ |

Try the hosted version with zero setup: **[Hosted Virtual One (`aosresearch.com`)](https://aosresearch.com/blog/introducing-v1)**

## Testing & Benchmarks

![Native Detector v7.7.0, Android Device Trust v1.1.0, and KeyAttestation v2.0.4 side-by-side results on Samsung Galaxy S23+](docs/assets/detector-passes.png)

For the one-shot validation APK launcher (`./tools/run-validation-suite.sh`) and full detector benchmark breakdown, see **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Play Integrity

<p align="center">
  <img src="docs/assets/play-integrity-samsung.png" alt="Play Integrity API Checker passing MEETS_BASIC_INTEGRITY, MEETS_DEVICE_INTEGRITY, and MEETS_STRONG_INTEGRITY on Samsung Galaxy S23+" width="320" />
</p>

For instructions on passing your own authorized `keybox.xml` on macOS and Linux Docker, see **[docs/PLAY_INTEGRITY.md](docs/PLAY_INTEGRITY.md)**.

## License

Licensed under the MIT License ([LICENSE](LICENSE)); `tools/hostlinkd/` is licensed under Apache-2.0 ([tools/hostlinkd/LICENSE](tools/hostlinkd/LICENSE)).

Not affiliated with Samsung, Qualcomm, or Google. Trademarks belong to their respective owners. Bring your own legally obtained firmware.
