#!/usr/bin/env python3
"""Offline ARM64 Linux kernel BTF + kallsyms + IKCFG offset extractor.

Pure Python (standard library only, zero external dependencies).
Extracts SELinux, task/cred/file, and DEFEX struct layouts and kallsyms
addresses directly from an uncompressed ARM64 kernel Image for dm2q-emu's
in-RAM SELinux policy loader (--sepolicy-profile).
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys


# ---------------------------------------------------------------------------
# ARM64 Image header & AArch64 instruction classification
# ---------------------------------------------------------------------------

ARM64_IMAGE_HEADER = struct.Struct("<IIQQQQQQ4sI")
ARM64_IMAGE_MAGIC = b"ARMd"


def parse_arm64_header(data: bytes) -> dict:
    if len(data) < ARM64_IMAGE_HEADER.size:
        raise ValueError("Image too small for ARM64 header")
    code0, code1, text_offset, image_size, flags, _, _, _, magic, _ = (
        ARM64_IMAGE_HEADER.unpack_from(data, 0)
    )
    if magic != ARM64_IMAGE_MAGIC:
        raise ValueError(f"Expected ARM64 Image magic {ARM64_IMAGE_MAGIC!r}, got {magic!r}")
    return {
        "code0": f"0x{code0:08x}",
        "code1": f"0x{code1:08x}",
        "textOffset": text_offset,
        "imageSize": image_size,
        "flags": f"0x{flags:x}",
    }


def classify_aarch64_prologue(word: int) -> str | None:
    """Classify an AArch64 function entry instruction word.

    Returns a short mnemonic tag if the word is a valid AArch64 function
    prologue / entry instruction, or None if unrecognized/suspicious.
    """
    if word == 0xD503233F:
        return "paciasp"
    if word == 0xD503237F:
        return "pacibsp"
    if (word & 0xFFFFFF3F) == 0xD503241F:
        return "bti"
    if word == 0xD503201F:
        return "nop"
    # STP Xt1, Xt2, [SP, #imm]! (pre-index) or [SP, #imm] (signed offset)
    if (word & 0xFFC003E0) in (0xA98003E0, 0xA90003E0):
        return "stp_sp"
    # SUB SP, SP, #imm (64-bit)
    if (word & 0xFF8003FF) == 0xD10003FF:
        return "sub_sp"
    # STR Xt, [SP, #imm]!
    if (word & 0xFFE00FE0) == 0xF8000FE0:
        return "str_sp"
    # MOV Xd, Xm (ORR Xd, XZR, Xm) / MOV Wd, Wm
    if (word & 0x7FE0FFE0) == 0x2A0003E0:
        return "mov_reg"
    # LDR Xt, [Xn, #imm] (e.g. ret_to_user / assembly entry)
    if (word & 0xFFC00000) == 0xF9400000:
        return "ldr_imm"
    # B / BL
    if (word & 0xFC000000) == 0x14000000:
        return "b"
    if (word & 0xFC000000) == 0x94000000:
        return "bl"
    # ADRP
    if (word & 0x9F000000) == 0x90000000:
        return "adrp"
    # MRS
    if (word & 0xFFF00000) == 0xD5300000:
        return "mrs"
    # MOVZ / MOVN
    if (word & 0x7F800000) in (0x52800000, 0x12800000):
        return "movz"
    return None


# ---------------------------------------------------------------------------
# IKCFG parser (embedded gzipped .config)
# ---------------------------------------------------------------------------


def parse_ikcfg(data: bytes) -> tuple[dict, str, dict]:
    st = data.find(b"IKCFG_ST")
    if st < 0:
        raise ValueError("IKCFG_ST marker not found in kernel Image")
    ed = data.find(b"IKCFG_ED", st + 8)
    if ed < 0:
        raise ValueError("IKCFG_ED marker not found after IKCFG_ST")
    raw_cfg = gzip.decompress(data[st + 8 : ed]).decode("utf-8", errors="replace")

    all_cfg: dict[str, str] = {}
    version_line = ""
    for line in raw_cfg.splitlines():
        if line.startswith("# Linux/") and not version_line:
            version_line = line[2:].strip()
        elif line.startswith("CONFIG_") and "=" in line:
            k, v = line.split("=", 1)
            all_cfg[k] = v

    def cfg_bool(key: str) -> bool:
        return all_cfg.get(key) == "y"

    def cfg_int(key: str, default: int | None = None) -> int | None:
        val = all_cfg.get(key)
        if val is None:
            return default
        return int(val, 0)

    va_bits = cfg_int("CONFIG_ARM64_VA_BITS")
    page_shift = cfg_int("CONFIG_ARM64_PAGE_SHIFT")
    if page_shift is None:
        if cfg_bool("CONFIG_ARM64_4K_PAGES"):
            page_shift = 12
        elif cfg_bool("CONFIG_ARM64_16K_PAGES"):
            page_shift = 14
        elif cfg_bool("CONFIG_ARM64_64K_PAGES"):
            page_shift = 16
    page_size = (1 << page_shift) if page_shift is not None else None

    selected = {
        "CONFIG_ARM64_VA_BITS": va_bits,
        "CONFIG_ARM64_PAGE_SHIFT": page_shift,
        "CONFIG_ARM64_PAGE_SIZE": page_size,
        "CONFIG_KALLSYMS": cfg_bool("CONFIG_KALLSYMS"),
        "CONFIG_KALLSYMS_ALL": cfg_bool("CONFIG_KALLSYMS_ALL"),
        "CONFIG_KALLSYMS_BASE_RELATIVE": cfg_bool("CONFIG_KALLSYMS_BASE_RELATIVE"),
        "CONFIG_KALLSYMS_ABSOLUTE_PERCPU": cfg_bool("CONFIG_KALLSYMS_ABSOLUTE_PERCPU"),
        "CONFIG_SECURITY_SELINUX": cfg_bool("CONFIG_SECURITY_SELINUX"),
        "CONFIG_SECURITY_SELINUX_DEVELOP": cfg_bool("CONFIG_SECURITY_SELINUX_DEVELOP"),
        "CONFIG_DEBUG_INFO_BTF": cfg_bool("CONFIG_DEBUG_INFO_BTF"),
        "CONFIG_ANDROID_BINDER_IPC": cfg_bool("CONFIG_ANDROID_BINDER_IPC"),
        "CONFIG_ARM64_PTR_AUTH": cfg_bool("CONFIG_ARM64_PTR_AUTH"),
        "CONFIG_ARM64_PTR_AUTH_KERNEL": cfg_bool("CONFIG_ARM64_PTR_AUTH_KERNEL"),
        "CONFIG_ARM64_BTI": cfg_bool("CONFIG_ARM64_BTI"),
        "CONFIG_ARM64_BTI_KERNEL": cfg_bool("CONFIG_ARM64_BTI_KERNEL"),
        "CONFIG_UNMAP_KERNEL_AT_EL0": cfg_bool("CONFIG_UNMAP_KERNEL_AT_EL0"),
        "CONFIG_RANDOMIZE_BASE": cfg_bool("CONFIG_RANDOMIZE_BASE"),
    }

    # Verify required config knobs
    if not va_bits or va_bits not in (39, 42, 48, 52):
        raise ValueError(f"Unexpected CONFIG_ARM64_VA_BITS={va_bits}")
    if page_size not in (4096, 16384, 65536):
        raise ValueError(f"Unexpected CONFIG_ARM64_PAGE_SIZE={page_size}")
    if not selected["CONFIG_KALLSYMS"]:
        raise ValueError("Kernel does not enable CONFIG_KALLSYMS")

    # Also extract full Linux banner string if present in Image
    banner_match = re.search(rb"Linux version [0-9]+\.[0-9]+\.[0-9]+[^\x00\n]{0,200}", data)
    kernel_release = ""
    if banner_match:
        banner = banner_match.group(0).decode("ascii", errors="replace").strip()
        parts = banner.split()
        kernel_release = parts[2] if len(parts) >= 3 else banner
    elif version_line:
        kernel_release = version_line

    meta = {
        "fileOffset": f"0x{st:x}",
        "endOffset": f"0x{ed:x}",
        "compressedBytes": ed - (st + 8),
        "header": version_line,
    }
    return selected, kernel_release, meta


# ---------------------------------------------------------------------------
# Embedded Linux BTF parser (pure Python)
# ---------------------------------------------------------------------------

BTF_HEADER = struct.Struct("<HBBIIIII")
BTF_MAGIC = 0xEB9F
BTF_MAGIC_BYTES = b"\x9f\xeb\x01\x00"

BTF_KIND_UNKN = 0
BTF_KIND_INT = 1
BTF_KIND_PTR = 2
BTF_KIND_ARRAY = 3
BTF_KIND_STRUCT = 4
BTF_KIND_UNION = 5
BTF_KIND_ENUM = 6
BTF_KIND_FWD = 7
BTF_KIND_TYPEDEF = 8
BTF_KIND_VOLATILE = 9
BTF_KIND_CONST = 10
BTF_KIND_RESTRICT = 11
BTF_KIND_FUNC = 12
BTF_KIND_FUNC_PROTO = 13
BTF_KIND_VAR = 14
BTF_KIND_DATASEC = 15
BTF_KIND_FLOAT = 16
BTF_KIND_DECL_TAG = 17
BTF_KIND_TYPE_TAG = 18
BTF_KIND_ENUM64 = 19

BTF_MODIFIERS = (
    BTF_KIND_TYPEDEF,
    BTF_KIND_CONST,
    BTF_KIND_VOLATILE,
    BTF_KIND_RESTRICT,
    BTF_KIND_TYPE_TAG,
)


class LayoutSource:
    """Answers structure layout queries. Subclasses provide struct_size() and offset_optional()."""

    def struct_size(self, name: str) -> int | None:
        raise NotImplementedError

    def offset_optional(self, struct_name: str, *path: str) -> int | None:
        raise NotImplementedError

    def offset(self, struct_name: str, *path: str) -> int:
        res = self.offset_optional(struct_name, *path)
        if res is None:
            raise KeyError(f"BTF field not found: {struct_name}.{'.'.join(path)}")
        return res

    def offset_any(self, struct_name: str, candidates: list[tuple[str, ...]]) -> int:
        for path in candidates:
            res = self.offset_optional(struct_name, *path)
            if res is not None:
                return res
        joined = ", ".join(".".join(c) for c in candidates)
        raise KeyError(f"None of [{joined}] found in BTF struct {struct_name}")


class BtfParser(LayoutSource):
    def __init__(self, data: bytes):
        self.file_offset, hdr = self._locate_btf(data)
        _, version, flags, hdr_len, type_off, type_len, str_off, str_len = hdr
        self.version = version
        self.flags = flags
        self.hdr_len = hdr_len
        self.type_len = type_len
        self.str_len = str_len

        type_base = self.file_offset + hdr_len + type_off
        str_base = self.file_offset + hdr_len + str_off
        self.strings = data[str_base : str_base + str_len]
        self.types: list[dict | None] = [None]  # 1-indexed per BTF spec
        self.by_name: dict[tuple[int, str], list[int]] = {}
        self._parse_types(data, type_base, type_base + type_len)

    @staticmethod
    def _locate_btf(data: bytes) -> tuple[int, tuple]:
        candidates = []
        pos = 0
        while True:
            idx = data.find(BTF_MAGIC_BYTES, pos)
            if idx < 0:
                break
            pos = idx + 4
            if idx + BTF_HEADER.size > len(data):
                continue
            hdr = BTF_HEADER.unpack_from(data, idx)
            magic, ver, flags, hdr_len, type_off, type_len, str_off, str_len = hdr
            if (
                magic == BTF_MAGIC
                and ver == 1
                and flags == 0
                and hdr_len == BTF_HEADER.size
                and type_off == 0
                and type_len >= 12
                and (type_len % 4) == 0
                and str_off == type_len
                and str_len >= 2
                and idx + hdr_len + str_off + str_len <= len(data)
            ):
                str_start = idx + hdr_len + str_off
                if data[str_start] == 0 and data[str_start + str_len - 1] == 0:
                    candidates.append((idx, hdr))
        if len(candidates) != 1:
            raise ValueError(f"Expected 1 embedded BTF blob in Image, found {len(candidates)}")
        return candidates[0]

    def _get_str(self, off: int) -> str:
        if off == 0:
            return ""
        end = self.strings.index(0, off)
        return self.strings[off:end].decode("utf-8", errors="replace")

    def _parse_types(self, data: bytes, pos: int, end: int) -> None:
        tid = 0
        unpack3 = struct.Struct("<III").unpack_from
        while pos < end:
            tid += 1
            name_off, info, size_or_type = unpack3(data, pos)
            pos += 12
            vlen = info & 0xFFFF
            kind = (info >> 24) & 0x1F
            kflag = (info >> 31) & 1
            name = self._get_str(name_off)
            entry: dict = {
                "id": tid,
                "kind": kind,
                "name": name,
                "vlen": vlen,
                "kflag": kflag,
                "size": size_or_type,
                "type": size_or_type,
            }
            if kind == BTF_KIND_INT:
                pos += 4
            elif kind == BTF_KIND_ARRAY:
                elem_type, idx_type, nelems = unpack3(data, pos)
                entry["elem_type"] = elem_type
                entry["idx_type"] = idx_type
                entry["nelems"] = nelems
                pos += 12
            elif kind in (BTF_KIND_STRUCT, BTF_KIND_UNION):
                members = []
                for _ in range(vlen):
                    m_name_off, m_type, m_off = unpack3(data, pos)
                    pos += 12
                    if kflag:
                        bitfield_size = m_off >> 24
                        bit_offset = m_off & 0xFFFFFF
                    else:
                        bitfield_size = 0
                        bit_offset = m_off
                    members.append((self._get_str(m_name_off), m_type, bit_offset, bitfield_size))
                entry["members"] = members
            elif kind in (BTF_KIND_ENUM, BTF_KIND_FUNC_PROTO):
                pos += vlen * 8
            elif kind in (BTF_KIND_VAR, BTF_KIND_DECL_TAG):
                pos += 4
            elif kind in (BTF_KIND_DATASEC, BTF_KIND_ENUM64):
                pos += vlen * 12
            elif kind in (
                BTF_KIND_UNKN,
                BTF_KIND_PTR,
                BTF_KIND_FWD,
                BTF_KIND_TYPEDEF,
                BTF_KIND_VOLATILE,
                BTF_KIND_CONST,
                BTF_KIND_RESTRICT,
                BTF_KIND_FUNC,
                BTF_KIND_FLOAT,
                BTF_KIND_TYPE_TAG,
            ):
                pass
            else:
                raise ValueError(f"Unsupported BTF kind {kind} at type_id={tid}")

            self.types.append(entry)
            if name and kind in (BTF_KIND_STRUCT, BTF_KIND_UNION, BTF_KIND_TYPEDEF):
                self.by_name.setdefault((kind, name), []).append(tid)

        if pos != end:
            raise ValueError(f"BTF type section parse ended at 0x{pos:x}, expected 0x{end:x}")

    def unwrap(self, type_id: int) -> dict:
        seen = 0
        while True:
            t = self.types[type_id]
            assert t is not None
            if t["kind"] in BTF_MODIFIERS:
                type_id = t["type"]
                seen += 1
                if seen > 32:
                    raise ValueError(f"BTF modifier cycle starting at type_id={type_id}")
            else:
                return t

    def find_struct_id(self, name: str) -> int | None:
        ids = self.by_name.get((BTF_KIND_STRUCT, name))
        if ids:
            return ids[0]
        ids = self.by_name.get((BTF_KIND_TYPEDEF, name))
        if ids:
            t = self.unwrap(ids[0])
            if t["kind"] in (BTF_KIND_STRUCT, BTF_KIND_UNION):
                return t["id"]
        ids = self.by_name.get((BTF_KIND_UNION, name))
        if ids:
            return ids[0]
        return None

    def struct_size(self, name: str) -> int | None:
        sid = self.find_struct_id(name)
        if sid is None:
            return None
        return self.unwrap(sid)["size"]

    def offset_optional(self, struct_name: str, *path: str) -> int | None:
        sid = self.find_struct_id(struct_name)
        if sid is None:
            return None
        cur_tid = sid
        total_bits = 0
        for field in path:
            t = self.unwrap(cur_tid)
            if t["kind"] not in (BTF_KIND_STRUCT, BTF_KIND_UNION):
                return None

            def search(st_t: dict, base_bits: int):
                for m_name, m_type, m_bit_off, m_bf in st_t["members"]:
                    if m_name == field:
                        return (base_bits + m_bit_off, m_type, m_bf)
                    if m_name == "":
                        sub = self.unwrap(m_type)
                        if sub["kind"] in (BTF_KIND_STRUCT, BTF_KIND_UNION):
                            found = search(sub, base_bits + m_bit_off)
                            if found is not None:
                                return found
                return None

            found = search(t, 0)
            if found is None:
                return None
            bit_off, cur_tid, bf_size = found
            if bf_size != 0 or (bit_off % 8) != 0:
                raise ValueError(
                    f"Non-byte-aligned field {struct_name}.{'.'.join(path)} "
                    f"(bit_off={bit_off}, bf_size={bf_size})"
                )
            total_bits += bit_off
        return total_bits // 8


class MeasuredLayouts(LayoutSource):
    """Layouts that kernel-layouts.py measured from source, for a kernel built without BTF."""

    def __init__(self, path: Path, image_sha256: str):
        document = json.loads(path.read_text())
        if document["imageSha256"] != image_sha256:
            raise ValueError(f"{path} was measured for another Image")
        self.source = document["source"]
        self.commit = document["commit"]
        self.structs = document["structs"]

    def struct_size(self, name: str) -> int | None:
        return self.structs[name]["size"] if name in self.structs else None

    def offset_optional(self, struct_name: str, *path: str) -> int | None:
        return self.structs.get(struct_name, {"offsets": {}})["offsets"].get(".".join(path))


# ---------------------------------------------------------------------------
# Embedded Linux 5.15+ kallsyms parser (pure Python)
# ---------------------------------------------------------------------------


def _step_kallsyms_name(data: bytes, off: int) -> tuple[int, int, int]:
    """Decode one ULEB128 length-prefixed kallsyms_names entry.

    Returns (payload_start, payload_len, next_off).
    """
    length = data[off]
    off += 1
    if length & 0x80:
        length = (length & 0x7F) | (data[off] << 7)
        off += 1
    return off, length, off + length


def _match_token_table(data: bytes, tt_start: int) -> tuple[int, int, int, list[str]] | None:
    """Check for kallsyms_token_table at tt_start, with kallsyms_token_index (256 x uint16_t) right after it."""
    tokens: list[str] = []
    tok_offs: list[int] = []
    off = tt_start
    for _ in range(256):
        end = data.find(0, off, off + 128)
        if end <= off or not all(0x20 <= byte <= 0x7E for byte in data[off:end]):
            return None
        tok_offs.append(off - tt_start)
        tokens.append(data[off:end].decode("ascii"))
        off = end + 1
    for align in (4, 8, 16, 32, 64, 128, 256):
        cand = (off + align - 1) & ~(align - 1)
        if cand + 512 <= len(data) and list(struct.unpack_from("<256H", data, cand)) == tok_offs:
            return tt_start, off, cand, tokens
    return None


def _match_kallsyms_names(data: bytes, markers_start: int, markers: tuple[int, ...]) -> tuple[int, int] | None:
    """Find the kallsyms_names table that these markers index. Returns (names_start, num_syms)."""
    approx = markers_start - markers[-1]
    for cand in range(approx, max(0, approx - 65536), -1):
        off = cand
        for _ in range(256):
            if off >= markers_start or data[off] == 0:
                off = -1
                break
            _, _, off = _step_kallsyms_name(data, off)
        if off - cand != markers[1]:
            continue
        # The last group ends before the markers, with only alignment zeros in between.
        off = cand + markers[-1]
        rem = 0
        while off < markers_start and data[off] != 0:
            _, _, off = _step_kallsyms_name(data, off)
            rem += 1
        if 0 < rem <= 256 and off <= markers_start and not any(data[off:markers_start]):
            return cand, (len(markers) - 1) * 256 + rem
    return None


def locate_kallsyms_names(data: bytes, tt_start: int) -> tuple[int, int, int]:
    """Locate kallsyms_names and kallsyms_markers. Returns (names_start, markers_start, num_syms).

    The markers (uint32_t, one per 256 symbols) end right before kallsyms_token_table up to Linux 6.0. Later
    kernels, and the android14-6.1 GKI, put kallsyms_seqs_of_names (3 bytes per symbol) in between.
    """
    max_syms = 1 << 20
    window = min(tt_start & ~3, 3 * max_syms + max_syms // 64 + 4096)
    base = tt_start - window
    words = struct.unpack_from(f"<{window // 4}I", data, base)
    end = len(words)
    found_run = False
    for first in range(len(words) - 2, -1, -1):
        if words[first] != 0:
            continue
        # A name entry takes 2 to about 130 bytes, so 256 of them bound the step between two markers.
        last = first
        while last + 1 < end and 512 <= words[last + 1] - words[last] <= 256 * 130:
            last += 1
        # The data that follows can continue the run by chance.
        for stop in range(last, max(first, last - 4), -1):
            markers = words[first : stop + 1]
            markers_start = base + first * 4
            if len(markers) < 2 or markers[-1] > markers_start:
                continue
            found_run = True
            match = _match_kallsyms_names(data, markers_start, markers)
            if match is None:
                continue
            gap = tt_start - (markers_start + len(markers) * 4)
            if gap < 256 or 0 <= gap - 3 * match[1] < 512:
                return match[0], markers_start, match[1]
    if not found_run:
        raise ValueError("Failed to locate kallsyms_markers")
    raise ValueError("Failed to locate kallsyms_names before kallsyms_markers")


def parse_kallsyms(data: bytes, absolute_percpu: bool = False) -> tuple[dict, list[tuple[int, str, str]], dict]:
    """Locate and decode Linux kallsyms tables from an uncompressed ARM64 Image."""
    # Step 1: Locate kallsyms_token_table & kallsyms_token_index.
    # Token 0x30..0x39 are always the single-digit ASCII strings "0\0".."9\0".
    digit_pat = b"0\x001\x002\x003\x004\x005\x006\x007\x008\x009\x00"
    pos = 0
    tt_match = None
    while True:
        idx = data.find(digit_pat, pos)
        if idx < 0:
            break
        pos = idx + 1
        cur = idx - 1
        if cur < 0 or data[cur] != 0:
            continue
        # Walk backwards across the 47 NUL-terminated printable ASCII tokens [1..47]
        ok = True
        for _ in range(47):
            end = cur
            while cur > 0 and 0x20 <= data[cur - 1] <= 0x7E:
                cur -= 1
            cur -= 1
            if cur < 0 or data[cur] != 0 or cur + 1 == end:
                ok = False
                break
        if not ok:
            continue
        # Token 0 starts the table, on an 8-byte boundary. What precedes it need not be a NUL.
        start = cur & ~7
        while tt_match is None and start >= 0 and all(0x20 <= byte <= 0x7E for byte in data[start:cur]):
            tt_match = _match_token_table(data, start)
            start -= 8
        if tt_match is not None:
            break

    if tt_match is None:
        raise ValueError("Failed to locate kallsyms_token_table / kallsyms_token_index in Image")

    tt_start, _tt_end, ti_start, tokens = tt_match

    # Steps 2 and 3: kallsyms_markers, and kallsyms_names before it
    names_start, markers_start, total_syms = locate_kallsyms_names(data, tt_start)

    # Step 4: Locate kallsyms_num_syms, kallsyms_relative_base, and kallsyms_offsets
    # In Linux 5.15 with CONFIG_KALLSYMS_BASE_RELATIVE=y, layout in .rodata is:
    #   kallsyms_offsets[num_syms] (4 bytes each)
    #   kallsyms_relative_base (8 bytes, aligned 8)
    #   kallsyms_num_syms (4 or 8 bytes, aligned 8)
    #   kallsyms_names[] (aligned 8)
    num_syms_off = None
    for delta in range(4, 260, 4):
        cand = names_start - delta
        if cand < 0:
            break
        val = struct.unpack_from("<I", data, cand)[0]
        if val == total_syms:
            num_syms_off = cand
            break
    if num_syms_off is None:
        raise ValueError(f"Could not find kallsyms_num_syms={total_syms} before kallsyms_names")

    rel_base_off = None
    rel_base = 0
    for delta in range(8, 264, 8):
        cand = num_syms_off - delta
        if cand < 0:
            break
        val = struct.unpack_from("<Q", data, cand)[0]
        # Valid ARM64 kernel virtual address (upper canonical, page aligned)
        if (val >> 48) == 0xFFFF and (val & 0xFFF) == 0 and val >= 0xFFFF800000000000:
            rel_base_off = cand
            rel_base = val
            break
    if rel_base_off is None:
        raise ValueError("Could not find kallsyms_relative_base before kallsyms_num_syms")

    # kallsyms_offsets ends at or just before rel_base_off (up to 4-byte alignment pad)
    offsets_start = None
    offsets_tuple = None
    for pad in (0, 4, 8, 12):
        cand = rel_base_off - pad - total_syms * 4
        if cand < 0:
            continue
        # Several symbols sit at offset 0, so a start one entry late looks right too. The tables are 8-byte
        # aligned, and with an odd symbol count the zero padding after the last entry gives it away.
        first_off = struct.unpack_from("<I", data, cand)[0]
        last_off = struct.unpack_from("<I", data, cand + (total_syms - 1) * 4)[0]
        if cand % 8 == 0 and first_off == 0 and last_off != 0:
            offsets_start = cand
            fmt = f"<{total_syms}i" if absolute_percpu else f"<{total_syms}I"
            offsets_tuple = struct.unpack_from(fmt, data, cand)
            break
    if offsets_start is None or offsets_tuple is None:
        raise ValueError("Could not locate kallsyms_offsets before kallsyms_relative_base")

    # Step 5: Decode all symbols
    symbols_by_name: dict[str, tuple[int, str, int]] = {}
    all_symbols: list[tuple[int, str, str]] = []
    off = names_start
    for i in range(total_syms):
        p_start, p_len, off = _step_kallsyms_name(data, off)
        decoded = "".join(tokens[data[p_start + j]] for j in range(p_len))
        sym_type = decoded[0]
        sym_name = decoded[1:]
        raw_off = offsets_tuple[i]
        if absolute_percpu and raw_off >= 0:
            addr = raw_off
        elif absolute_percpu and raw_off < 0:
            addr = rel_base - 1 - raw_off
        else:
            addr = rel_base + raw_off
        all_symbols.append((addr, sym_type, sym_name))

    # Compute symbol sizes from next strictly greater address
    for i, (addr, sym_type, sym_name) in enumerate(all_symbols):
        size = 0
        for j in range(i + 1, len(all_symbols)):
            if all_symbols[j][0] > addr:
                size = all_symbols[j][0] - addr
                break
        if sym_name not in symbols_by_name:
            symbols_by_name[sym_name] = (addr, sym_type, size)

    meta = {
        "numSyms": total_syms,
        "relativeBase": f"0x{rel_base:016x}",
        "offsetsFileOffset": f"0x{offsets_start:x}",
        "relativeBaseFileOffset": f"0x{rel_base_off:x}",
        "numSymsFileOffset": f"0x{num_syms_off:x}",
        "namesFileOffset": f"0x{names_start:x}",
        "markersFileOffset": f"0x{markers_start:x}",
        "tokenTableFileOffset": f"0x{tt_start:x}",
        "tokenIndexFileOffset": f"0x{ti_start:x}",
    }
    return symbols_by_name, all_symbols, meta



TRACKED_SYMBOLS = [
    "_text",
    "_etext",
    "_stext",
    "_sinittext",
    "init_task",
    "init_cred",
    "init_signals",
    "sel_write_load",
    "selinux_state",
    "selinux_blob_sizes",
    "security_load_policy",
    "creds_hash",
    "creds_fast_hash",
    "avc_has_perm_noaudit",
    "avc_has_perm",
    "sel_read_enforce",
    "sel_write_enforce",
]

REQUIRED_SYMBOLS = [
    "_text",
    "_etext",
    "init_task",
    "sel_write_load",
    "selinux_state",
    "selinux_blob_sizes",
    "security_load_policy",
]

# Samsung DEFEX keeps its own copy of every task's credentials.
DEFEX_MARKER_PREFIX = "task_defex_"
DEFEX_REQUIRED_SYMBOLS = ["creds_hash", "creds_fast_hash"]

PROLOGUE_VALIDATED_SYMBOLS = [
    "sel_write_load",
    "security_load_policy",
]


def required_symbols(names) -> list[str]:
    required = list(REQUIRED_SYMBOLS)
    if any(name.startswith(DEFEX_MARKER_PREFIX) for name in names):
        required += DEFEX_REQUIRED_SYMBOLS
    return required


def extract_structs(btf: LayoutSource) -> dict:
    """Extract task, cred, path, and SELinux struct offsets needed by SePolicyRam."""
    structs: dict[str, dict] = {}

    def add_struct(name: str, fields: list[tuple[str, tuple[str, ...]]], optional: bool = False):
        size = btf.struct_size(name)
        if size is None:
            if optional:
                return
            raise KeyError(f"Required BTF struct missing: {name}")
        offsets = {}
        for key, path in fields:
            off = btf.offset_optional(name, *path)
            if off is not None:
                offsets[key] = off
        structs[name] = {"size": size, "offsets": offsets}

    add_struct("task_struct", [
        ("pid", ("pid",)),
        ("tgid", ("tgid",)),
        ("mm", ("mm",)),
        ("cred", ("cred",)),
        ("real_cred", ("real_cred",)),
        ("group_leader", ("group_leader",)),
        ("tasks", ("tasks",)),
        ("signal", ("signal",)),
        ("thread_node", ("thread_node",)),
        ("comm", ("comm",)),
    ])

    add_struct("cred", [
        ("uid", ("uid", "val")),
        ("gid", ("gid", "val")),
        ("suid", ("suid", "val")),
        ("sgid", ("sgid", "val")),
        ("euid", ("euid", "val")),
        ("egid", ("egid", "val")),
        ("fsuid", ("fsuid", "val")),
        ("fsgid", ("fsgid", "val")),
        ("cap_inheritable", ("cap_inheritable", "cap")),
        ("cap_permitted", ("cap_permitted", "cap")),
        ("cap_effective", ("cap_effective", "cap")),
        ("cap_bset", ("cap_bset", "cap")),
        ("cap_ambient", ("cap_ambient", "cap")),
        ("security", ("security",)),
    ])

    add_struct("task_security_struct", [
        ("osid", ("osid",)),
        ("sid", ("sid",)),
        ("exec_sid", ("exec_sid",)),
    ], optional=True)

    add_struct("cred_security_struct", [
        ("osid", ("osid",)),
        ("sid", ("sid",)),
        ("exec_sid", ("exec_sid",)),
    ], optional=True)

    add_struct("mm_struct", [
        ("pgd", ("pgd",)),
        ("exe_file", ("exe_file",)),
    ])

    add_struct("signal_struct", [
        ("thread_head", ("thread_head",)),
    ])

    add_struct("selinux_state", [
        ("enforcing", ("enforcing",)),
        ("checkreqprot", ("checkreqprot",)),
        ("initialized", ("initialized",)),
        ("status_page", ("status_page",)),
        ("avc", ("avc",)),
        ("policy", ("policy",)),
    ])

    add_struct("selinux_policy", [
        ("sidtab", ("sidtab",)),
        ("policydb", ("policydb",)),
        ("map", ("map",)),
        ("latest_granting", ("latest_granting",)),
    ])

    add_struct("sidtab", [
        ("roots", ("roots",)),
        ("count", ("count",)),
        ("isids", ("isids",)),
    ])

    add_struct("sidtab_isid_entry", [
        ("set", ("set",)),
        ("entry", ("entry",)),
    ])

    add_struct("sidtab_entry", [
        ("sid", ("sid",)),
        ("hash", ("hash",)),
        ("context", ("context",)),
    ])

    add_struct("context", [
        ("user", ("user",)),
        ("role", ("role",)),
        ("type", ("type",)),
        ("len", ("len",)),
        ("str", ("str",)),
    ])

    add_struct("file", [
        ("f_path", ("f_path",)),
    ])

    add_struct("path", [
        ("mnt", ("mnt",)),
        ("dentry", ("dentry",)),
    ])

    add_struct("dentry", [
        ("d_parent", ("d_parent",)),
        ("d_name", ("d_name",)),
        ("d_iname", ("d_iname",)),
    ])

    add_struct("qstr", [
        ("len", ("len",)),
        ("name", ("name",)),
    ])

    return structs


def build_profile(image_path: Path, profile_name: str, layouts_path: Path | None = None) -> dict:
    data = image_path.read_bytes()
    image_sha256 = hashlib.sha256(data).hexdigest()

    arm64_hdr = parse_arm64_header(data)
    config, kernel_release, ikcfg_meta = parse_ikcfg(data)
    if layouts_path is not None:
        btf = MeasuredLayouts(layouts_path, image_sha256)
        layout_meta = {"layouts": {"source": btf.source, "commit": btf.commit}}
    elif config["CONFIG_DEBUG_INFO_BTF"]:
        btf = BtfParser(data)
        layout_meta = {
            "btf": {
                "fileOffset": f"0x{btf.file_offset:x}",
                "version": btf.version,
                "typeCount": len(btf.types) - 1,
                "typeLen": btf.type_len,
                "strLen": btf.str_len,
            }
        }
    else:
        raise ValueError("Kernel does not enable CONFIG_DEBUG_INFO_BTF and no --layouts file was given")

    structs = extract_structs(btf)
    sym_map, _all_syms, ksym_meta = parse_kallsyms(
        data, absolute_percpu=config["CONFIG_KALLSYMS_ABSOLUTE_PERCPU"]
    )

    missing_req = [s for s in required_symbols(sym_map) if s not in sym_map]
    if missing_req:
        raise ValueError(f"Required kallsyms symbols missing: {missing_req}")

    text_va = sym_map["_text"][0]
    extracted_syms: dict[str, dict] = {}
    for name in TRACKED_SYMBOLS:
        if name not in sym_map:
            continue
        addr, sym_type, sym_size = sym_map[name]
        text_off = addr - text_va
        in_file = 0 <= text_off <= len(data) - 4
        word = struct.unpack_from("<I", data, text_off)[0] if in_file else None
        prologue = (
            classify_aarch64_prologue(word)
            if (word is not None and sym_type in ("T", "t") and name not in ("_text", "_etext"))
            else None
        )
        if name in PROLOGUE_VALIDATED_SYMBOLS and (word is None or prologue is None):
            raise ValueError(
                f"Symbol {name} at 0x{addr:016x} (off 0x{text_off:x}) does not point to a valid AArch64 prologue"
            )
        entry: dict = {
            "addr": f"0x{addr:016x}",
            "addrInt": addr,
            "textOffset": text_off,
            "textOffsetHex": f"0x{text_off:x}",
            "type": sym_type,
            "size": sym_size,
            "inFile": in_file,
            "insn": f"0x{word:08x}" if word is not None else None,
            "insnInt": word,
        }
        if prologue is not None:
            entry["prologue"] = prologue
        extracted_syms[name] = entry

    # Cross-check init_task.comm == "swapper" directly inside Image
    init_task_off = sym_map["init_task"][0] - text_va
    comm_off = structs["task_struct"]["offsets"]["comm"]
    if not (0 <= init_task_off + comm_off + 16 <= len(data)):
        raise ValueError("init_task.comm offset falls outside Image")
    raw_comm = data[init_task_off + comm_off : init_task_off + comm_off + 16]
    init_comm = raw_comm.split(b"\x00", 1)[0].decode("ascii", errors="replace")
    if not init_comm.startswith("swapper"):
        raise ValueError(f"BTF/kallsyms cross-check failed: init_task+0x{comm_off:x} = {raw_comm!r}")

    task_offsets = structs["task_struct"]["offsets"]
    for field_name, symbol, addend in (
        ("cred", "init_cred", 0),
        ("real_cred", "init_cred", 0),
        ("signal", "init_signals", 0),
        ("group_leader", "init_task", 0),
        ("tasks", "init_task", task_offsets["tasks"]),
    ):
        if symbol not in sym_map:
            continue
        pointer = struct.unpack_from("<Q", data, init_task_off + task_offsets[field_name])[0]
        if pointer != sym_map[symbol][0] + addend:
            raise ValueError(f"Layout cross-check failed: init_task.{field_name} = 0x{pointer:x}")

    derived_sites: dict = {}
    vm_addrs = {sym_map[name][0] for name in ("__vmalloc_node_range", "__vmalloc_node", "vmalloc") if name in sym_map}
    if "sel_write_load" in sym_map and vm_addrs:
        swl_addr, _, swl_size = sym_map["sel_write_load"]
        swl_start = swl_addr - text_va
        swl_end = min(len(data), swl_start + min(swl_size, 4096))
        vm_calls = []
        for off in range(swl_start, swl_end - 3, 4):
            insn = struct.unpack_from("<I", data, off)[0]
            if (insn & 0xFC000000) == 0x94000000:
                imm26 = insn & 0x03FFFFFF
                if imm26 & 0x02000000:
                    imm26 -= 0x04000000
                call_pc = text_va + off
                if call_pc + (imm26 << 2) in vm_addrs:
                    vm_calls.append({
                        "callAddr": f"0x{call_pc:016x}",
                        "callAddrInt": call_pc,
                        "callTextOffset": off,
                        "callInsn": f"0x{insn:08x}",
                        "callInsnInt": insn,
                    })
        derived_sites["sel_write_load_vmalloc_calls"] = vm_calls

    return {
        "schemaVersion": 1,
        "profile": profile_name,
        "kernelRelease": kernel_release,
        "imageSize": len(data),
        "imageSha256": image_sha256,
        "arm64Header": arm64_hdr,
        "ikcfg": ikcfg_meta,
        "config": config,
        **layout_meta,
        "kallsyms": ksym_meta,
        "structs": structs,
        "symbols": extracted_syms,
        "derivedSites": derived_sites,
        "validation": {
            "btfParsedCleanly": "btf" in layout_meta,
            "kallsymsCountVerified": True,
            "initTaskComm": init_comm,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to uncompressed ARM64 kernel Image")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (defaults to stdout)")
    parser.add_argument("--profile", default="sm-s916b-stock", help="Profile identifier recorded in output JSON")
    parser.add_argument("--layouts", type=Path, default=None, help="Optional measured struct layouts JSON")
    args = parser.parse_args()

    profile = build_profile(args.image, args.profile, args.layouts)
    rendered = json.dumps(profile, indent=2) + "\n"

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(
            f"[extract-kernel-offsets] wrote {args.out} "
            f"(kallsyms={profile['kallsyms']['numSyms']}, symbols={len(profile['symbols'])}, "
            f"init_task.comm={profile['validation']['initTaskComm']!r})",
            file=sys.stderr,
        )
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
