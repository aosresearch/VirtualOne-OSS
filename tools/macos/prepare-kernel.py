#!/usr/bin/env python3
"""Prepare a macOS HVF-compatible kernel Image from a stock SM-S916B Image.

Stock Samsung SM-S916B kernels include a handful of AArch64 `IRG Xd, Xn, XZR`
(FEAT_MTE) instructions (0x9adf1000..0x9adf13ff) that execute even when
ID_AA64PFR1_EL1.MTE is 0. Apple Silicon M1-M4 CPUs do not implement FEAT_MTE,
so HVF traps those instructions to guest EL1 as Undefined Instruction panics.

Rewriting `IRG Xd, Xn, XZR` to `AND Xd, Xn, #0x00ffffffffffffff`
(0x9240dc00..0x9240dfff) preserves the canonical tag-cleared pointer behavior
without touching the source Image in boot-inputs/.
"""

import hashlib
import os
import pathlib
import sys


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: prepare-kernel.py <input-Image> <output-Image>\n")
        return 2

    in_path = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    stamp_path = pathlib.Path(str(out_path) + ".sha256")

    if not in_path.is_file():
        sys.stderr.write(f"prepare-kernel: missing input kernel {in_path}\n")
        return 1

    raw = in_path.read_bytes()
    in_sha = hashlib.sha256(raw).hexdigest()

    if out_path.is_file() and stamp_path.is_file():
        if stamp_path.read_text().strip() == in_sha:
            return 0

    data = bytearray(raw)
    patched = 0
    limit = len(data) - (len(data) % 4)
    for off in range(0, limit, 4):
        word = int.from_bytes(data[off : off + 4], "little")
        # IRG Xd, Xn, XZR: 1001 1010 110 11111 0001 00 Rn(5) Rd(5)
        if (word & 0xFFFFFC00) == 0x9ADF1000:
            replacement = 0x9240DC00 | (word & 0x3FF)  # AND Xd, Xn, #0x00ffffffffffffff
            data[off : off + 4] = replacement.to_bytes(4, "little")
            patched += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pathlib.Path(f"{out_path}.tmp.{os.getpid()}")
    tmp_path.write_bytes(data)
    os.chmod(tmp_path, 0o644)
    tmp_path.replace(out_path)
    stamp_path.write_text(in_sha + "\n")

    if patched:
        sys.stderr.write(f"prepare-kernel: rewrote {patched} FEAT_MTE IRG instruction(s) for macOS HVF -> {out_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
