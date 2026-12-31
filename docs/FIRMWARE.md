# Firmware

This repository holds no Samsung, Qualcomm or Google firmware, and no disk
images or snapshots. You need your own legally obtained stock package for the
SM-S916B. Do not add firmware to a commit or an issue; `.gitignore` leaves out
`boot-inputs/`, `run-macos/` and `run-linux/`.

## What you need

- One zip with the `BL_`, `AP_`, `CP_` and `CSC_` archives (`*.tar.md5`), as the
  usual download tools save it. The builder checks the MD5 trailer of each.
- `lz4` (`brew install lz4`) and Python 3.
- Free space for the unpacked archives and the disk image. Both are far larger
  than the zip.

## Build the boot inputs

```sh
python3 tools/build-firmware.py PATH/TO/FIRMWARE.zip boot-inputs/stock
```

| File | Contents |
| --- | --- |
| `Image` | the kernel from `boot.img` |
| `dtb-dm2q.dtb` | the device tree with the overlay for the board revision applied |
| `ramdisk.cpio` | the ramdisks |
| `cmdline` | the kernel command line |
| `disk.img` | a GPT disk with the partitions of the package |

`--work DIR` puts the unpacked archives somewhere else, and `--keep-work` keeps
them. `--board-revision N` picks another device tree overlay (default 13).

## Where changes go

The emulator never writes to `boot-inputs/`. On a Mac, `run-stock.sh` makes an
APFS copy-on-write clone in `run-macos/` on the first start; the container keeps
its copy in the `dm2q-data` volume. Next to it are
`.efs-overlay`, `.k250a` and `.hwvault`, with the efs data and the state of the
secure elements. Copy, move or delete the four together; Android cannot decrypt
its data without the matching sidecars.

For a factory-new phone, stop the emulator and delete
`run-macos/stock-disk.img` with its sidecars, or run `docker compose down -v`.

## Keybox

Without `--keybox`, key attestation uses the public AOSP software keys
(`tools/macos/aosp-keybox.xml`), whose chain ends at the AOSP test root. They are
published test keys, not secrets.
