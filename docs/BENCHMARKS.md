# Testing & Benchmarks (APK Validation Suite)

Run the one-shot validation launcher to download, boot, and install all six open-source detector APKs ready for manual testing:

```sh
./tools/run-validation-suite.sh
# Optional: supply your own authorized attestation keybox or attach to an already-running phone
./tools/run-validation-suite.sh --keybox /path/to/your-keybox.xml
./tools/run-validation-suite.sh --no-boot
./tools/run-validation-suite.sh --download-only
```

## What `./tools/run-validation-suite.sh` does step by step

1. **Downloads all 6 official APKs in parallel** from their upstream GitHub Releases into `.cache/validator-apks/` (verifies APK/ZIP headers and reuses cached files on subsequent runs): **Native Detector v7.7.0**, **Android Device Trust v1.1.0**, **KeyAttestation v2.0.4**, **Kknd Root Detector v3.3**, **Duck Detector nightly**, and **VD-Infos v2.31**.
2. **Boots the phone if not already running** (unless `--no-boot` is passed): launches `./tools/macos/run-with-viewer.sh` on Apple Silicon macOS or `docker compose up -d` on Linux `x86_64`, forwarding `--keybox PATH` via `DM2Q_KEYBOX` on a fresh start.
3. **Waits for ADB and full Android boot** (`sys.boot_completed=1`, up to 240 s) — automatically attaches to `hostlinkd` on `127.0.0.1:15555` when running (zero USB debugging required), falling back to `127.0.0.1:5555` unless `--serial` or `$DM2Q_ADB_SERIAL` is set.
4. **Installs every APK via `adb install -r`** and prints per-app `installed` / `FAILED` status (if Play Protect or Android asks for install confirmation, approve it in the viewer).
5. **Wakes the display and dismisses the lock screen**, then exits leaving the phone running at `http://localhost:8080`. It never opens apps, accepts disclaimers, or modifies system partitions — open and run each detector yourself.

> Tip: With the macOS one-touch `hostlinkd` setup, USB debugging is already OFF while all 6 APKs install. On Linux Docker or `--fresh` boots using standard USB ADB, turn **USB debugging / Developer options** back off in Android Settings before running the detectors.

## Diagnostic APK Results

Live diagnostic APK results captured on Android 17 Samsung Galaxy S23+ (`SM-S916B`, `hostlinkd` locked + SELinux Enforcing + Verified Boot Green):

| Benchmark APK | Version / Upstream | Result (`SM-S916B`) | Details |
| --- | --- | --- | --- |
| **Native Detector** | `v7.7.0` (`reveny/Android-Native-Root-Detector`) | **PASS** | *"The Environment is normal — No modifications to the environment are detected."* |
| **Android Device Trust** | `v1.1.0` (`reveny/Android-Device-Trust`) | **PASS** | *"Device verified — No emulator or modification signal was reported."* (live server attestation) |
| **KeyAttestation** | `v2.0.4` (`VisionR1/KeyAttestation`) | **PASS (HW Locked & Verified)** | `Bootloader is locked`, `KeyMint 2.0 (TrustedEnvironment)`, `deviceLocked=true`, `verifiedBootState=Verified` *(expected AOSP test-keybox banner when no OEM keybox is supplied)* |
| **Duck Detector** | `nightly-2026-12-30` (`eltavine/Duck-Detector-Refactoring`, 22 modules) | **18/22 Clear/Info** | `ADB Runtime`, `ART Runtime`, `Mount`, `SELinux Enforcing`, `Root Managers`, `Play Integrity Fix`, `Kernel Check`, `SU`, `Virtualization`, `Location`, `Zygote heap` all Clean; `2 Danger` (default AOSP test keybox + cold-boot bootstrap prop); `2 Warning` (`Custom ROM` 1 build-prop signal + `Native Root` 1 review item) |
| **Kknd Root Detector** | `v3.3` (71 native checks) | **70/71 PASS, 0 Warnings** | `Runtime Injection`, `Mount Namespace`, `Root Managers` PASS; `1 High` (`Build Field Coherence` from cold-boot prop override) |

*Measured on our Android 17 `hostlinkd` locked/enforcing test rig; not yet re-run inside macOS HVF or Linux `x86_64` Docker containers.*

![Native Detector v7.7.0, Android Device Trust v1.1.0, and KeyAttestation v2.0.4 side-by-side results on Samsung Galaxy S23+](assets/detector-passes.png)
