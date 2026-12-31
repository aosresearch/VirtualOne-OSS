#!/usr/bin/env python3
"""Zero-dependency pure-Python SELinux binary policy v30 parser and hostlinkd patcher.

Builds an in-RAM SELinux policy for dm2q-emu (--sepolicy-ram) without modifying
disk.img, system, vendor, boot, or vbmeta. Preserves SELinux Enforcing mode
(zero permissive domains) and adds a single scoped `hl_guest_worker` domain for
hostlinkd-dm2q-guest.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from typing import Any


SELINUX_MAGIC = 0xF97CFF8C
SUPPORTED_VERSION = 30

# AVTAB specified bitmasks (Linux security/selinux/ss/avtab.h)
AVTAB_ALLOWED = 0x0001
AVTAB_AUDITALLOW = 0x0002
AVTAB_AUDITDENY = 0x0004
AVTAB_TRANSITION = 0x0010
AVTAB_MEMBER = 0x0020
AVTAB_CHANGE = 0x0040
AVTAB_XPERMS_ALLOWED = 0x0100
AVTAB_XPERMS_AUDITALLOW = 0x0200
AVTAB_XPERMS_DONTAUDIT = 0x0400
AVTAB_XPERMS = AVTAB_XPERMS_ALLOWED | AVTAB_XPERMS_AUDITALLOW | AVTAB_XPERMS_DONTAUDIT

# Constraint expression constants (Linux security/selinux/ss/constraint.h)
CEXPR_NAMES = 5
CEXPR_TYPE = 4

# TypeSet flags
TYPE_STAR = 1
TYPE_COMP = 2

# Type properties
TYPE_PROP_PRIMARY = 1  # Normal concrete type (primary=1, flavor=TYPE_TYPE=0)


# ---------------------------------------------------------------------------
# Binary reader / writer helpers
# ---------------------------------------------------------------------------


class BinReader:
    __slots__ = ("data", "pos", "length")

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.length = len(data)

    def u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def u16(self) -> int:
        v = struct.unpack_from("<H", self.data, self.pos)[0]
        self.pos += 2
        return v

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.data, self.pos)[0]
        self.pos += 4
        return v

    def u64(self) -> int:
        v = struct.unpack_from("<Q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def raw(self, n: int) -> bytes:
        end = self.pos + n
        if end > self.length:
            raise ValueError(f"Unexpected EOF reading {n} bytes at offset {self.pos} (len={self.length})")
        out = self.data[self.pos : end]
        self.pos = end
        return out


class BinWriter:
    __slots__ = ("chunks",)

    def __init__(self):
        self.chunks: list[bytes] = []

    def u8(self, v: int) -> None:
        self.chunks.append(struct.pack("<B", v))

    def u16(self, v: int) -> None:
        self.chunks.append(struct.pack("<H", v))

    def u32(self, v: int) -> None:
        self.chunks.append(struct.pack("<I", v))

    def u64(self, v: int) -> None:
        self.chunks.append(struct.pack("<Q", v))

    def pack(self, fmt: str, *vals: Any) -> None:
        self.chunks.append(struct.pack(fmt, *vals))

    def raw(self, b: bytes) -> None:
        self.chunks.append(b)

    def finish(self) -> bytes:
        return b"".join(self.chunks)


# ---------------------------------------------------------------------------
# SELinux v30 data structures
# ---------------------------------------------------------------------------


@dataclass
class EBitmap:
    mapsize: int = 64
    highbit: int = 0
    nodes: list[tuple[int, int]] = field(default_factory=list)  # (startbit, u64 map)

    @classmethod
    def read(cls, r: BinReader) -> "EBitmap":
        mapsize = r.u32()
        highbit = r.u32()
        count = r.u32()
        if mapsize != 64:
            raise ValueError(f"Unsupported ebitmap mapsize={mapsize}")
        nodes = [(r.u32(), r.u64()) for _ in range(count)]
        return cls(mapsize=mapsize, highbit=highbit, nodes=nodes)

    def write(self, w: BinWriter) -> None:
        w.pack("<III", self.mapsize, self.highbit, len(self.nodes))
        for sb, m in self.nodes:
            w.pack("<IQ", sb, m)

    def bits(self) -> set[int]:
        out: set[int] = set()
        for sb, m in self.nodes:
            for b in range(64):
                if m & (1 << b):
                    out.add(sb + b)
        return out

    def get_bit(self, bit: int) -> bool:
        if bit < 0 or bit >= self.highbit:
            return False
        sb_target = (bit // 64) * 64
        mask = 1 << (bit % 64)
        for sb, m in self.nodes:
            if sb == sb_target:
                return (m & mask) != 0
            if sb > sb_target:
                break
        return False

    def set_bit(self, bit: int) -> None:
        if bit < 0:
            raise ValueError(f"Invalid negative ebitmap bit: {bit}")
        sb_target = (bit // 64) * 64
        mask = 1 << (bit % 64)
        for idx, (sb, m) in enumerate(self.nodes):
            if sb == sb_target:
                self.nodes[idx] = (sb, m | mask)
                if sb_target + 64 > self.highbit:
                    self.highbit = sb_target + 64
                return
            if sb > sb_target:
                self.nodes.insert(idx, (sb_target, mask))
                if sb_target + 64 > self.highbit:
                    self.highbit = sb_target + 64
                return
        self.nodes.append((sb_target, mask))
        self.highbit = sb_target + 64

    @classmethod
    def from_bits(cls, bits: set[int]) -> "EBitmap":
        eb = cls(mapsize=64, highbit=0, nodes=[])
        for b in sorted(bits):
            eb.set_bit(b)
        return eb

    def validate(self) -> None:
        if self.mapsize != 64:
            raise ValueError(f"Invalid ebitmap mapsize {self.mapsize}")
        if (self.highbit % 64) != 0:
            raise ValueError(f"ebitmap highbit {self.highbit} not multiple of 64")
        if not self.nodes:
            if self.highbit != 0:
                raise ValueError(f"empty ebitmap has non-zero highbit {self.highbit}")
            return
        prev_sb = -1
        for sb, m in self.nodes:
            if (sb % 64) != 0 or sb <= prev_sb or m == 0:
                raise ValueError(f"Malformed ebitmap node (sb={sb}, prev={prev_sb}, m={hex(m)})")
            prev_sb = sb
        if self.highbit != prev_sb + 64:
            raise ValueError(f"ebitmap highbit {self.highbit} != last_sb+64 ({prev_sb + 64})")


@dataclass
class MlsLevel:
    sens: int
    cat: EBitmap

    @classmethod
    def read(cls, r: BinReader) -> "MlsLevel":
        return cls(sens=r.u32(), cat=EBitmap.read(r))

    def write(self, w: BinWriter) -> None:
        w.u32(self.sens)
        self.cat.write(w)


@dataclass
class MlsRange:
    items: int
    low: MlsLevel
    high: MlsLevel | None

    @classmethod
    def read(cls, r: BinReader) -> "MlsRange":
        items = r.u32()
        low_sens = r.u32()
        high_sens = r.u32() if items > 1 else low_sens
        low_cat = EBitmap.read(r)
        high_cat = EBitmap.read(r) if items > 1 else None
        low = MlsLevel(sens=low_sens, cat=low_cat)
        high = MlsLevel(sens=high_sens, cat=high_cat) if (items > 1 and high_cat is not None) else None
        return cls(items=items, low=low, high=high)

    def write(self, w: BinWriter) -> None:
        w.u32(self.items)
        w.u32(self.low.sens)
        if self.items > 1:
            assert self.high is not None
            w.u32(self.high.sens)
        self.low.cat.write(w)
        if self.items > 1:
            assert self.high is not None
            self.high.cat.write(w)


@dataclass
class ContextStruct:
    user: int
    role: int
    type_val: int
    mls_range: MlsRange | None

    @classmethod
    def read(cls, r: BinReader, mls: bool) -> "ContextStruct":
        u = r.u32()
        ro = r.u32()
        t = r.u32()
        mr = MlsRange.read(r) if mls else None
        return cls(user=u, role=ro, type_val=t, mls_range=mr)

    def write(self, w: BinWriter, mls: bool) -> None:
        w.pack("<III", self.user, self.role, self.type_val)
        if mls:
            assert self.mls_range is not None
            self.mls_range.write(w)


@dataclass
class TypeSet:
    types: EBitmap
    negset: EBitmap
    flags: int

    @classmethod
    def read(cls, r: BinReader) -> "TypeSet":
        return cls(types=EBitmap.read(r), negset=EBitmap.read(r), flags=r.u32())

    def write(self, w: BinWriter) -> None:
        self.types.write(w)
        self.negset.write(w)
        w.u32(self.flags)

    def matches(self, attr_bits_0based: set[int]) -> bool:
        in_pos = bool(self.flags & TYPE_STAR) or bool(attr_bits_0based & self.types.bits())
        in_neg = bool(attr_bits_0based & self.negset.bits())
        matched = in_pos and not in_neg
        if self.flags & TYPE_COMP:
            matched = not matched
        return matched


@dataclass
class ConstraintExpr:
    expr_type: int
    attr: int
    op: int
    names: EBitmap | None = None
    type_names: TypeSet | None = None

    @classmethod
    def read(cls, r: BinReader) -> "ConstraintExpr":
        et = r.u32()
        attr = r.u32()
        op = r.u32()
        names = None
        type_names = None
        if et == CEXPR_NAMES:
            names = EBitmap.read(r)
            type_names = TypeSet.read(r)
        return cls(expr_type=et, attr=attr, op=op, names=names, type_names=type_names)

    def write(self, w: BinWriter) -> None:
        w.pack("<III", self.expr_type, self.attr, self.op)
        if self.expr_type == CEXPR_NAMES:
            assert self.names is not None and self.type_names is not None
            self.names.write(w)
            self.type_names.write(w)


@dataclass
class ConstraintNode:
    perms: int | None  # None for validatetrans
    exprs: list[ConstraintExpr]

    @classmethod
    def read(cls, r: BinReader, is_validatetrans: bool) -> "ConstraintNode":
        perms = None if is_validatetrans else r.u32()
        nexpr = r.u32()
        exprs = [ConstraintExpr.read(r) for _ in range(nexpr)]
        return cls(perms=perms, exprs=exprs)

    def write(self, w: BinWriter, is_validatetrans: bool) -> None:
        if not is_validatetrans:
            assert self.perms is not None
            w.u32(self.perms)
        w.u32(len(self.exprs))
        for e in self.exprs:
            e.write(w)


@dataclass
class CommonEntry:
    key: bytes
    value: int
    perm_nprim: int
    perms: list[tuple[bytes, int]]


@dataclass
class ClassEntry:
    key: bytes
    comkey: bytes
    value: int
    perm_nprim: int
    perms: list[tuple[bytes, int]]
    constraints: list[ConstraintNode]
    validatetrans: list[ConstraintNode]
    default_user: int
    default_role: int
    default_range: int
    default_type: int


@dataclass
class RoleEntry:
    key: bytes
    value: int
    bounds: int
    dominates: EBitmap
    types: EBitmap


@dataclass
class TypeEntry:
    key: bytes
    value: int
    properties: int
    bounds: int


@dataclass
class UserEntry:
    key: bytes
    value: int
    bounds: int
    roles: EBitmap
    exp_range: MlsRange | None
    dflt_level: MlsLevel | None


@dataclass
class BoolEntry:
    key: bytes
    value: int
    state: int


@dataclass
class LevelEntry:
    key: bytes
    isalias: int
    level: MlsLevel


@dataclass
class CatEntry:
    key: bytes
    value: int
    isalias: int


@dataclass
class AvtabItem:
    source_type: int
    target_type: int
    target_class: int
    specified: int
    datum: int | bytes  # u32 for standard rules, 34-byte raw blob for xperms


@dataclass
class CondExpr:
    expr_type: int
    bool_val: int


@dataclass
class CondNode:
    cur_state: int
    exprs: list[CondExpr]
    true_list: list[AvtabItem]
    false_list: list[AvtabItem]


@dataclass
class SePolicyV30:
    policy_str: bytes
    version: int
    config: int
    sym_num: int
    ocon_num: int
    policycaps: EBitmap
    permissive_map: EBitmap

    commons_nprim: int
    commons: list[CommonEntry]
    classes_nprim: int
    classes: list[ClassEntry]
    roles_nprim: int
    roles: list[RoleEntry]
    types_nprim: int
    types: list[TypeEntry]
    users_nprim: int
    users: list[UserEntry]
    bools_nprim: int
    bools: list[BoolEntry]
    levels_nprim: int
    levels: list[LevelEntry]
    cats_nprim: int
    cats: list[CatEntry]

    avtab: list[AvtabItem]
    cond_list: list[CondNode]
    role_tr: list[tuple[int, int, int, int]]
    role_allow: list[tuple[int, int]]
    filename_trans: list[tuple[bytes, int, int, int, int]]
    ocontexts: list[list[Any]]
    genfs: list[tuple[bytes, list[tuple[bytes, int, ContextStruct]]]]
    range_tr: list[tuple[int, int, int, MlsRange]]
    type_attr_map: list[EBitmap]

    @property
    def mls(self) -> bool:
        return (self.config & 1) != 0

    @classmethod
    def parse(cls, data: bytes) -> "SePolicyV30":
        r = BinReader(data)
        magic = r.u32()
        if magic != SELINUX_MAGIC:
            raise ValueError(f"Bad SELinux policy magic: {hex(magic)} (expected {hex(SELINUX_MAGIC)})")
        slen = r.u32()
        policy_str = r.raw(slen)
        version = r.u32()
        if version != SUPPORTED_VERSION:
            raise ValueError(f"Unsupported SELinux policy version {version} (expected {SUPPORTED_VERSION})")
        config = r.u32()
        sym_num = r.u32()
        ocon_num = r.u32()
        if sym_num != 8 or ocon_num != 7:
            raise ValueError(f"Unexpected sym_num={sym_num} ocon_num={ocon_num}")
        mls = (config & 1) != 0

        policycaps = EBitmap.read(r)
        permissive_map = EBitmap.read(r)

        # 0: commons
        commons_nprim, commons_nel = r.u32(), r.u32()
        commons: list[CommonEntry] = []
        for _ in range(commons_nel):
            kl, val, pnprim, pnel = r.u32(), r.u32(), r.u32(), r.u32()
            key = r.raw(kl)
            perms = []
            for _ in range(pnel):
                pkl, pval = r.u32(), r.u32()
                perms.append((r.raw(pkl), pval))
            commons.append(CommonEntry(key=key, value=val, perm_nprim=pnprim, perms=perms))

        # 1: classes
        classes_nprim, classes_nel = r.u32(), r.u32()
        classes: list[ClassEntry] = []
        for _ in range(classes_nel):
            kl, cl, val, pnprim, pnel, ncons = r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32()
            key = r.raw(kl)
            comkey = r.raw(cl)
            perms = []
            for _ in range(pnel):
                pkl, pval = r.u32(), r.u32()
                perms.append((r.raw(pkl), pval))
            constraints = [ConstraintNode.read(r, False) for _ in range(ncons)]
            nvt = r.u32()
            validatetrans = [ConstraintNode.read(r, True) for _ in range(nvt)]
            du, dr, drng, dt = r.u32(), r.u32(), r.u32(), r.u32()
            classes.append(
                ClassEntry(
                    key=key,
                    comkey=comkey,
                    value=val,
                    perm_nprim=pnprim,
                    perms=perms,
                    constraints=constraints,
                    validatetrans=validatetrans,
                    default_user=du,
                    default_role=dr,
                    default_range=drng,
                    default_type=dt,
                )
            )

        # 2: roles
        roles_nprim, roles_nel = r.u32(), r.u32()
        roles: list[RoleEntry] = []
        for _ in range(roles_nel):
            kl, val, bounds = r.u32(), r.u32(), r.u32()
            key = r.raw(kl)
            dom = EBitmap.read(r)
            tps = EBitmap.read(r)
            roles.append(RoleEntry(key=key, value=val, bounds=bounds, dominates=dom, types=tps))

        # 3: types
        types_nprim, types_nel = r.u32(), r.u32()
        types: list[TypeEntry] = []
        for _ in range(types_nel):
            kl, val, props, bounds = r.u32(), r.u32(), r.u32(), r.u32()
            key = r.raw(kl)
            types.append(TypeEntry(key=key, value=val, properties=props, bounds=bounds))

        # 4: users
        users_nprim, users_nel = r.u32(), r.u32()
        users: list[UserEntry] = []
        for _ in range(users_nel):
            kl, val, bounds = r.u32(), r.u32(), r.u32()
            key = r.raw(kl)
            u_roles = EBitmap.read(r)
            exp_range = MlsRange.read(r) if mls else None
            dflt_level = MlsLevel.read(r) if mls else None
            users.append(
                UserEntry(
                    key=key,
                    value=val,
                    bounds=bounds,
                    roles=u_roles,
                    exp_range=exp_range,
                    dflt_level=dflt_level,
                )
            )

        # 5: bools
        bools_nprim, bools_nel = r.u32(), r.u32()
        bools: list[BoolEntry] = []
        for _ in range(bools_nel):
            val, state, kl = r.u32(), r.u32(), r.u32()
            key = r.raw(kl)
            bools.append(BoolEntry(key=key, value=val, state=state))

        # 6: levels
        levels_nprim, levels_nel = r.u32(), r.u32()
        levels: list[LevelEntry] = []
        for _ in range(levels_nel):
            kl, isalias = r.u32(), r.u32()
            key = r.raw(kl)
            lvl = MlsLevel.read(r)
            levels.append(LevelEntry(key=key, isalias=isalias, level=lvl))

        # 7: cats
        cats_nprim, cats_nel = r.u32(), r.u32()
        cats: list[CatEntry] = []
        for _ in range(cats_nel):
            kl, val, isalias = r.u32(), r.u32(), r.u32()
            key = r.raw(kl)
            cats.append(CatEntry(key=key, value=val, isalias=isalias))

        # AVTAB
        def read_avtab_item() -> AvtabItem:
            st, tt, tc, spec = r.u16(), r.u16(), r.u16(), r.u16()
            if spec & AVTAB_XPERMS:
                datum: int | bytes = r.raw(34)
            else:
                datum = r.u32()
            return AvtabItem(source_type=st, target_type=tt, target_class=tc, specified=spec, datum=datum)

        av_nel = r.u32()
        avtab = [read_avtab_item() for _ in range(av_nel)]

        # Conditional list
        cond_len = r.u32()
        cond_list: list[CondNode] = []
        for _ in range(cond_len):
            cur_state = r.u32()
            expr_len = r.u32()
            exprs = [CondExpr(expr_type=r.u32(), bool_val=r.u32()) for _ in range(expr_len)]
            true_len = r.u32()
            true_list = [read_avtab_item() for _ in range(true_len)]
            false_len = r.u32()
            false_list = [read_avtab_item() for _ in range(false_len)]
            cond_list.append(
                CondNode(cur_state=cur_state, exprs=exprs, true_list=true_list, false_list=false_list)
            )

        # Role transitions (v30)
        rt_nel = r.u32()
        role_tr = [(r.u32(), r.u32(), r.u32(), r.u32()) for _ in range(rt_nel)]

        # Role allow
        ra_nel = r.u32()
        role_allow = [(r.u32(), r.u32()) for _ in range(ra_nel)]

        # Filename transitions (v30)
        ft_nel = r.u32()
        filename_trans = []
        for _ in range(ft_nel):
            nl = r.u32()
            name = r.raw(nl)
            filename_trans.append((name, r.u32(), r.u32(), r.u32(), r.u32()))

        # Ocontexts (7 tables)
        ocontexts: list[list[Any]] = []
        for i in range(ocon_num):
            nel = r.u32()
            entries: list[Any] = []
            for _ in range(nel):
                if i == 0:  # ISID
                    entries.append((r.u32(), ContextStruct.read(r, mls)))
                elif i == 1:  # FS
                    entries.append((r.raw(r.u32()), ContextStruct.read(r, mls), ContextStruct.read(r, mls)))
                elif i == 2:  # PORT
                    entries.append((r.u32(), r.u32(), r.u32(), ContextStruct.read(r, mls)))
                elif i == 3:  # NETIF
                    entries.append((r.raw(r.u32()), ContextStruct.read(r, mls), ContextStruct.read(r, mls)))
                elif i == 4:  # NODE
                    entries.append((r.u32(), r.u32(), ContextStruct.read(r, mls)))
                elif i == 5:  # FSUSE
                    behavior = r.u32()
                    name = r.raw(r.u32())
                    entries.append((behavior, name, ContextStruct.read(r, mls)))
                elif i == 6:  # NODE6
                    entries.append((r.raw(32), ContextStruct.read(r, mls)))
            ocontexts.append(entries)

        # Genfs
        genfs_nel = r.u32()
        genfs = []
        for _ in range(genfs_nel):
            fstype = r.raw(r.u32())
            onel = r.u32()
            oentries = []
            for _ in range(onel):
                path_b = r.raw(r.u32())
                sclass = r.u32()
                ctx = ContextStruct.read(r, mls)
                oentries.append((path_b, sclass, ctx))
            genfs.append((fstype, oentries))

        # Range transitions (if MLS)
        range_tr = []
        if mls:
            rng_nel = r.u32()
            for _ in range(rng_nel):
                range_tr.append((r.u32(), r.u32(), r.u32(), MlsRange.read(r)))

        # Type-attribute map (types_nprim ebitmaps)
        type_attr_map = [EBitmap.read(r) for _ in range(types_nprim)]

        if r.pos != r.length:
            raise ValueError(f"Trailing bytes after parsing v30 policy: pos={r.pos} len={r.length}")

        return cls(
            policy_str=policy_str,
            version=version,
            config=config,
            sym_num=sym_num,
            ocon_num=ocon_num,
            policycaps=policycaps,
            permissive_map=permissive_map,
            commons_nprim=commons_nprim,
            commons=commons,
            classes_nprim=classes_nprim,
            classes=classes,
            roles_nprim=roles_nprim,
            roles=roles,
            types_nprim=types_nprim,
            types=types,
            users_nprim=users_nprim,
            users=users,
            bools_nprim=bools_nprim,
            bools=bools,
            levels_nprim=levels_nprim,
            levels=levels,
            cats_nprim=cats_nprim,
            cats=cats,
            avtab=avtab,
            cond_list=cond_list,
            role_tr=role_tr,
            role_allow=role_allow,
            filename_trans=filename_trans,
            ocontexts=ocontexts,
            genfs=genfs,
            range_tr=range_tr,
            type_attr_map=type_attr_map,
        )

    def serialize(self) -> bytes:
        w = BinWriter()
        mls = self.mls

        # Header
        w.pack("<II", SELINUX_MAGIC, len(self.policy_str))
        w.raw(self.policy_str)
        w.pack("<IIII", self.version, self.config, self.sym_num, self.ocon_num)

        self.policycaps.write(w)
        self.permissive_map.write(w)

        # 0: commons
        w.pack("<II", self.commons_nprim, len(self.commons))
        for c in self.commons:
            w.pack("<IIII", len(c.key), c.value, c.perm_nprim, len(c.perms))
            w.raw(c.key)
            for pk, pv in c.perms:
                w.pack("<II", len(pk), pv)
                w.raw(pk)

        # 1: classes
        w.pack("<II", self.classes_nprim, len(self.classes))
        for cl in self.classes:
            w.pack("<IIIIII", len(cl.key), len(cl.comkey), cl.value, cl.perm_nprim, len(cl.perms), len(cl.constraints))
            w.raw(cl.key)
            w.raw(cl.comkey)
            for pk, pv in cl.perms:
                w.pack("<II", len(pk), pv)
                w.raw(pk)
            for cn in cl.constraints:
                cn.write(w, False)
            w.u32(len(cl.validatetrans))
            for vt in cl.validatetrans:
                vt.write(w, True)
            w.pack("<IIII", cl.default_user, cl.default_role, cl.default_range, cl.default_type)

        # 2: roles
        w.pack("<II", self.roles_nprim, len(self.roles))
        for ro in self.roles:
            w.pack("<III", len(ro.key), ro.value, ro.bounds)
            w.raw(ro.key)
            ro.dominates.write(w)
            ro.types.write(w)

        # 3: types
        w.pack("<II", self.types_nprim, len(self.types))
        for t in self.types:
            w.pack("<IIII", len(t.key), t.value, t.properties, t.bounds)
            w.raw(t.key)

        # 4: users
        w.pack("<II", self.users_nprim, len(self.users))
        for u in self.users:
            w.pack("<III", len(u.key), u.value, u.bounds)
            w.raw(u.key)
            u.roles.write(w)
            if mls:
                assert u.exp_range is not None and u.dflt_level is not None
                u.exp_range.write(w)
                u.dflt_level.write(w)

        # 5: bools
        w.pack("<II", self.bools_nprim, len(self.bools))
        for b in self.bools:
            w.pack("<III", b.value, b.state, len(b.key))
            w.raw(b.key)

        # 6: levels
        w.pack("<II", self.levels_nprim, len(self.levels))
        for lv in self.levels:
            w.pack("<II", len(lv.key), lv.isalias)
            w.raw(lv.key)
            lv.level.write(w)

        # 7: cats
        w.pack("<II", self.cats_nprim, len(self.cats))
        for ct in self.cats:
            w.pack("<III", len(ct.key), ct.value, ct.isalias)
            w.raw(ct.key)

        # AVTAB
        def write_avtab_item(item: AvtabItem) -> None:
            w.pack("<HHHH", item.source_type, item.target_type, item.target_class, item.specified)
            if item.specified & AVTAB_XPERMS:
                assert isinstance(item.datum, (bytes, bytearray)) and len(item.datum) == 34
                w.raw(item.datum)
            else:
                assert isinstance(item.datum, int)
                w.u32(item.datum)

        w.u32(len(self.avtab))
        for item in self.avtab:
            write_avtab_item(item)

        # Conds
        w.u32(len(self.cond_list))
        for cn in self.cond_list:
            w.pack("<II", cn.cur_state, len(cn.exprs))
            for ex in cn.exprs:
                w.pack("<II", ex.expr_type, ex.bool_val)
            w.u32(len(cn.true_list))
            for item in cn.true_list:
                write_avtab_item(item)
            w.u32(len(cn.false_list))
            for item in cn.false_list:
                write_avtab_item(item)

        # Role trans & role allow
        w.u32(len(self.role_tr))
        for r0, t0, c0, nr in self.role_tr:
            w.pack("<IIII", r0, t0, c0, nr)
        w.u32(len(self.role_allow))
        for r0, nr in self.role_allow:
            w.pack("<II", r0, nr)

        # Filename trans
        w.u32(len(self.filename_trans))
        for name, st, tt, tc, ot in self.filename_trans:
            w.u32(len(name))
            w.raw(name)
            w.pack("<IIII", st, tt, tc, ot)

        # Ocontexts
        for i, entries in enumerate(self.ocontexts):
            w.u32(len(entries))
            for e in entries:
                if i == 0:
                    w.u32(e[0])
                    e[1].write(w, mls)
                elif i == 1:
                    w.u32(len(e[0]))
                    w.raw(e[0])
                    e[1].write(w, mls)
                    e[2].write(w, mls)
                elif i == 2:
                    w.pack("<III", e[0], e[1], e[2])
                    e[3].write(w, mls)
                elif i == 3:
                    w.u32(len(e[0]))
                    w.raw(e[0])
                    e[1].write(w, mls)
                    e[2].write(w, mls)
                elif i == 4:
                    w.pack("<II", e[0], e[1])
                    e[2].write(w, mls)
                elif i == 5:
                    w.pack("<II", e[0], len(e[1]))
                    w.raw(e[1])
                    e[2].write(w, mls)
                elif i == 6:
                    w.raw(e[0])
                    e[1].write(w, mls)

        # Genfs
        w.u32(len(self.genfs))
        for fstype, oentries in self.genfs:
            w.u32(len(fstype))
            w.raw(fstype)
            w.u32(len(oentries))
            for path_b, sclass, ctx in oentries:
                w.u32(len(path_b))
                w.raw(path_b)
                w.u32(sclass)
                ctx.write(w, mls)

        # Range trans
        if mls:
            w.u32(len(self.range_tr))
            for st, tt, tc, mr in self.range_tr:
                w.pack("<III", st, tt, tc)
                mr.write(w)

        # Type-attribute map
        if len(self.type_attr_map) != self.types_nprim:
            raise ValueError(
                f"type_attr_map length ({len(self.type_attr_map)}) != types_nprim ({self.types_nprim})"
            )
        for eb in self.type_attr_map:
            eb.validate()
            eb.write(w)

        return w.finish()

    def validate(self) -> None:
        self.policycaps.validate()
        self.permissive_map.validate()
        if len(self.type_attr_map) != self.types_nprim:
            raise ValueError("type_attr_map count mismatch")
        for eb in self.type_attr_map:
            eb.validate()
        for ro in self.roles:
            ro.dominates.validate()
            ro.types.validate()
        for cl in self.classes:
            for cn in cl.constraints + cl.validatetrans:
                for ex in cn.exprs:
                    if ex.expr_type == CEXPR_NAMES:
                        assert ex.names is not None and ex.type_names is not None
                        ex.names.validate()
                        ex.type_names.types.validate()
                        ex.type_names.negset.validate()
        # Check zero duplicate non-xperms AVTAB keys (Linux avtab_read fails with -EEXIST)
        seen_std: set[tuple[int, int, int, int]] = set()
        seen_xp: set[tuple[int, int, int, int, int, int]] = set()
        for item in self.avtab:
            if item.source_type < 1 or item.source_type > self.types_nprim:
                raise ValueError(f"AVTAB source_type out of range: {item.source_type}")
            if item.target_type < 1 or item.target_type > self.types_nprim:
                raise ValueError(f"AVTAB target_type out of range: {item.target_type}")
            if item.target_class < 1 or item.target_class > self.classes_nprim:
                raise ValueError(f"AVTAB target_class out of range: {item.target_class}")
            if item.specified & AVTAB_XPERMS:
                assert isinstance(item.datum, (bytes, bytearray))
                xp_key = (item.source_type, item.target_type, item.target_class, item.specified, item.datum[0], item.datum[1])
                if xp_key in seen_xp:
                    raise ValueError(f"Duplicate AVTAB xperms key: {xp_key}")
                seen_xp.add(xp_key)
            else:
                key = (item.source_type, item.target_type, item.target_class, item.specified)
                if key in seen_std:
                    raise ValueError(f"Duplicate AVTAB key: {key}")
                seen_std.add(key)


# ---------------------------------------------------------------------------
# Scoped hostlinkd-dm2q-guest Policy Patcher
# ---------------------------------------------------------------------------

SERIAL_PERMS = ("read", "write", "open", "getattr", "setattr", "ioctl")

HOSTLINK_ALLOW_RULES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    # /data/local/tmp staging, sockets, pipes, and binaries
    ("HL", "shell_data_file", "dir", ("create", "read", "write", "open", "getattr", "setattr", "search", "add_name", "remove_name", "rmdir", "reparent")),
    ("HL", "shell_data_file", "file", ("create", "read", "write", "open", "getattr", "setattr", "unlink", "rename", "execute", "execute_no_trans", "map", "relabelfrom", "ioctl", "lock")),
    ("HL", "shell_data_file", "lnk_file", ("create", "read", "write", "getattr", "setattr", "unlink", "rename")),
    ("HL", "shell_data_file", "sock_file", ("create", "read", "write", "getattr", "setattr", "unlink")),
    ("HL", "shell_data_file", "fifo_file", ("create", "read", "write", "open", "getattr", "setattr", "unlink", "ioctl")),
    ("HL", "system_file", "file", ("read", "open", "getattr", "execute", "execute_no_trans", "map")),
    ("HL", "appdomain_tmpfs", "file", ("create", "read", "write", "getattr", "setattr", "map", "open", "unlink", "ioctl", "lock")),
    ("HL", "tmpfs", "dir", ("search", "read", "open", "getattr", "write", "add_name", "remove_name")),
    ("HL", "tmpfs", "file", ("create", "read", "write", "getattr", "setattr", "map", "open", "unlink", "ioctl", "lock")),
    # Process, file descriptor, and clock sync capabilities for hostlinkd-dm2q-guest
    ("HL", "HL", "capability", ("chown", "fowner", "dac_override", "dac_read_search", "kill", "setuid", "setgid", "sys_admin", "setpcap", "net_bind_service", "sys_time")),
    ("HL", "HL", "cap_userns", ("chown", "fowner", "dac_override", "dac_read_search", "kill", "setuid", "setgid", "sys_admin", "setpcap", "net_bind_service")),
    ("HL", "HL", "process", ("fork", "sigchld", "sigkill", "sigstop", "signull", "signal", "getsched", "setsched", "getsession", "getpgid", "setpgid", "getcap", "setcap", "getattr", "setrlimit", "setexec", "setfscreate")),
    ("HL", "HL", "fd", ("use",)),
    ("HL", "HL", "fifo_file", ("create", "read", "write", "open", "getattr", "setattr", "ioctl", "lock")),
    ("HL", "HL", "unix_stream_socket", ("create", "bind", "listen", "accept", "connect", "connectto", "read", "write", "getattr", "setattr", "getopt", "setopt", "shutdown", "ioctl")),
    ("HL", "HL", "unix_dgram_socket", ("create", "bind", "connect", "sendto", "read", "write", "getattr", "setattr", "getopt", "setopt", "shutdown", "ioctl")),
    ("HL", "HL", "tcp_socket", ("create", "bind", "listen", "accept", "connect", "read", "write", "getattr", "setattr", "getopt", "setopt", "shutdown", "ioctl")),
    ("HL", "HL", "udp_socket", ("create", "bind", "connect", "read", "write", "getattr", "getopt", "setopt", "shutdown", "ioctl")),
    ("HL", "HL", "netlink_route_socket", ("create", "bind", "read", "write", "getattr", "getopt", "setopt", "nlmsg_read")),
    ("HL", "HL", "binder", ("call", "transfer", "impersonate")),
    # Android framework services, binder IPC, procfs, and loopback forwarding
    ("HL", "permissionmgr_service", "service_manager", ("find",)),
    ("HL", "activity_service", "service_manager", ("find",)),
    ("HL", "package_service", "service_manager", ("find",)),
    ("HL", "settings_service", "service_manager", ("find",)),
    ("HL", "apex_module_data_file", "dir", ("search", "getattr")),
    ("HL", "domain", "dir", ("search", "open", "read", "getattr")),
    ("HL", "domain", "file", ("open", "read", "getattr")),
    ("HL", "domain", "lnk_file", ("read", "getattr")),
    ("HL", "domain", "process", ("getattr",)),
    ("HL", "proc", "dir", ("search", "open", "read", "getattr")),
    ("HL", "proc", "file", ("open", "read", "getattr")),
    ("HL", "proc_net", "dir", ("search", "open", "read", "getattr")),
    ("HL", "proc_net", "file", ("open", "read", "getattr")),
    ("HL", "node", "tcp_socket", ("node_bind",)),
    ("HL", "port", "tcp_socket", ("name_bind", "name_connect")),
    ("HL", "binder_device", "chr_file", ("read", "write", "open", "getattr", "ioctl", "map")),
    ("HL", "servicemanager", "binder", ("call", "transfer")),
    ("servicemanager", "HL", "binder", ("call", "transfer")),
    ("servicemanager", "HL", "dir", ("search",)),
    ("servicemanager", "HL", "file", ("read", "open")),
    ("servicemanager", "HL", "process", ("getattr",)),
    ("HL", "system_server", "binder", ("call", "transfer")),
    ("system_server", "HL", "binder", ("call", "transfer")),
    ("system_server", "HL", "fd", ("use",)),
    ("system_server", "HL", "fifo_file", ("read", "write", "getattr", "ioctl")),
    # Content providers and uiautomator IPC
    ("HL", "appdomain", "binder", ("call", "transfer")),
    ("HL", "appdomain", "fd", ("use",)),
    ("appdomain", "HL", "fd", ("use",)),
    # Clean handoff of stdio FDs from initial bootstrap shell before stopping adbd
    ("HL", "adbd", "fd", ("use",)),
    ("HL", "adbd", "unix_stream_socket", ("read", "write", "getattr", "getopt", "setopt", "shutdown")),
    ("adbd", "HL", "fd", ("use",)),
    ("adbd", "HL", "process", ("sigchld",)),
    ("HL", "shell", "fd", ("use",)),
    ("HL", "shell", "fifo_file", ("read", "write", "getattr", "ioctl")),
    ("HL", "shell", "unix_stream_socket", ("create", "bind", "listen", "accept", "connect", "connectto", "read", "write", "getattr", "setattr", "getopt", "setopt", "shutdown", "ioctl")),
    ("HL", "devpts", "chr_file", ("read", "write", "open", "getattr", "ioctl")),
    # Serial link (/dev/ttyHS2), PTYs, shell/toolbox exec, cgroup detach, and stopping stock adbd
    ("HL", "serial_device", "chr_file", SERIAL_PERMS),
    ("HL", "tty_device", "chr_file", ("read", "write", "open", "getattr", "setattr", "ioctl")),
    ("HL", "ptmx_device", "chr_file", ("read", "write", "open", "getattr", "ioctl")),
    ("HL", "shell_exec", "file", ("read", "open", "getattr", "execute", "execute_no_trans", "map")),
    ("HL", "toolbox_exec", "file", ("read", "open", "getattr", "execute", "execute_no_trans", "map")),
    ("HL", "property_socket", "sock_file", ("write", "getattr")),
    ("HL", "init", "unix_stream_socket", ("connectto",)),
    ("HL", "powerctl_prop", "property_service", ("set",)),
    ("HL", "ctl_adbd_prop", "property_service", ("set",)),
    ("HL", "ctl_stop_prop", "property_service", ("set",)),
    ("HL", "usb_control_prop", "property_service", ("set",)),
    ("HL", "usb_prop", "property_service", ("set",)),
    ("HL", "system_prop", "property_service", ("set",)),
    ("HL", "cgroup_v2", "dir", ("search", "getattr")),
    ("HL", "cgroup_v2", "file", ("open", "read", "write", "getattr")),
    # Staging and scrubbing temporary bootstrap /data/misc/adb/adb_keys during setup
    ("HL", "adb_keys_file", "dir", ("create", "search", "read", "write", "open", "getattr", "setattr", "add_name", "remove_name")),
    ("HL", "adb_keys_file", "file", ("create", "read", "write", "open", "getattr", "setattr", "unlink", "relabelfrom", "relabelto")),
    ("HL", "adb_data_file", "dir", ("create", "search", "read", "write", "open", "getattr", "setattr", "add_name", "remove_name")),
    ("HL", "adb_data_file", "file", ("create", "read", "write", "open", "getattr", "setattr", "unlink", "relabelfrom", "relabelto")),
    ("HL", "system_data_file", "dir", ("search", "read", "write", "open", "getattr", "add_name", "remove_name")),
    ("HL", "apk_data_file", "dir", ("search", "open", "read", "getattr")),
    ("HL", "apk_data_file", "file", ("open", "read", "getattr", "map")),
    ("HL", "app_data_file", "dir", ("search", "open", "read", "getattr")),
    ("HL", "app_data_file", "file", ("open", "read", "getattr", "map")),
    ("HL", "dalvikcache_data_file", "dir", ("search", "open", "read", "getattr")),
    ("HL", "dalvikcache_data_file", "file", ("open", "read", "getattr", "map")),
    ("HL", "system_data_file", "dir", ("search", "open", "read", "getattr")),
    ("HL", "system_data_file", "file", ("open", "read", "getattr", "map")),
    ("HL", "vendor_file", "dir", ("search", "open", "read", "getattr")),
    ("HL", "vendor_file", "file", ("open", "read", "getattr", "map", "execute")),
    ("HL", "kernel", "security", ("compute_av", "check_context")),
    # Allow bootstrap shell to prime sidtab via /sys/fs/selinux/context
    ("shell", "kernel", "security", ("check_context",)),
)

HOSTLINK_TYPE_TRANSITIONS: tuple[tuple[str, str, str, str], ...] = (
    ("HL", "tmpfs", "file", "appdomain_tmpfs"),
)


def _build_class_perm_maps(policy: SePolicyV30) -> dict[str, tuple[int, dict[str, int]]]:
    commons_map: dict[bytes, dict[str, int]] = {}
    for c in policy.commons:
        commons_map[c.key] = {pk.decode("ascii"): pv for pk, pv in c.perms}
    classes_map: dict[str, tuple[int, dict[str, int]]] = {}
    for cl in policy.classes:
        pmap = dict(commons_map.get(cl.comkey, {}))
        for pk, pv in cl.perms:
            pmap[pk.decode("ascii")] = pv
        classes_map[cl.key.decode("ascii")] = (cl.value, pmap)
    return classes_map


def patch_hostlink_policy(
    policy: SePolicyV30,
    domain_name: str = "hl_guest_worker",
    serial_type: str | None = None,
    app_replies: bool = True,
    graphics_dumps: bool = True,
) -> dict[str, Any]:
    """Mutate a parsed v30 policy in-place to add the scoped hostlinkd domain."""
    type_by_name = {t.key.decode("ascii"): t for t in policy.types}
    class_map = _build_class_perm_maps(policy)

    role_by_name = {ro.key.decode("ascii"): ro for ro in policy.roles}
    if "r" not in role_by_name:
        raise ValueError("Policy missing expected role 'r'")
    role_r = role_by_name["r"]
    user_u = next((u for u in policy.users if u.key == b"u"), None)
    if user_u is None:
        raise ValueError("Policy missing expected user 'u'")

    created_new_type = False
    if domain_name in type_by_name:
        hl_type_val = type_by_name[domain_name].value
    else:
        hl_type_val = policy.types_nprim + 1
        policy.types_nprim += 1
        new_entry = TypeEntry(
            key=domain_name.encode("ascii"),
            value=hl_type_val,
            properties=TYPE_PROP_PRIMARY,
            bounds=0,
        )
        policy.types.append(new_entry)
        type_by_name[domain_name] = new_entry
        created_new_type = True

    hl_bit = hl_type_val - 1

    attr_names = ("domain", "mlstrustedsubject", "netdomain", "coredomain")
    hl_attr_bits: set[int] = {hl_bit}
    assigned_attrs: list[str] = []
    for aname in attr_names:
        if aname in type_by_name:
            hl_attr_bits.add(type_by_name[aname].value - 1)
            assigned_attrs.append(aname)

    if created_new_type:
        policy.type_attr_map.append(EBitmap.from_bits(hl_attr_bits))
    else:
        eb = policy.type_attr_map[hl_bit]
        for b in hl_attr_bits:
            eb.set_bit(b)

    role_r.types.set_bit(hl_bit)

    constraints_updated = 0
    for cl in policy.classes:
        for cn in cl.constraints + cl.validatetrans:
            for ex in cn.exprs:
                if ex.expr_type == CEXPR_NAMES and (ex.attr & CEXPR_TYPE):
                    assert ex.names is not None and ex.type_names is not None
                    if ex.type_names.matches(hl_attr_bits):
                        if not ex.names.get_bit(hl_bit):
                            ex.names.set_bit(hl_bit)
                            constraints_updated += 1

    std_index: dict[tuple[int, int, int, int], int] = {}
    xp_seen: set[tuple[int, int, int, int, int, int]] = set()
    for idx, item in enumerate(policy.avtab):
        if item.specified & AVTAB_XPERMS:
            assert isinstance(item.datum, (bytes, bytearray))
            xp_seen.add((item.source_type, item.target_type, item.target_class, item.specified, item.datum[0], item.datum[1]))
        else:
            std_index[(item.source_type, item.target_type, item.target_class, item.specified)] = idx

    rules_added = 0
    rules_merged = 0
    rules_skipped = 0

    def add_allow(st: int, tt: int, tc: int, perm_mask: int) -> None:
        nonlocal rules_added, rules_merged
        if perm_mask == 0:
            return
        key = (st, tt, tc, AVTAB_ALLOWED)
        if key in std_index:
            item = policy.avtab[std_index[key]]
            assert isinstance(item.datum, int)
            if (item.datum | perm_mask) != item.datum:
                item.datum |= perm_mask
                rules_merged += 1
        else:
            std_index[key] = len(policy.avtab)
            policy.avtab.append(AvtabItem(st, tt, tc, AVTAB_ALLOWED, perm_mask))
            rules_added += 1

    def add_transition(st: int, tt: int, tc: int, otype: int) -> None:
        nonlocal rules_added, rules_merged
        key = (st, tt, tc, AVTAB_TRANSITION)
        if key in std_index:
            item = policy.avtab[std_index[key]]
            if item.datum != otype:
                item.datum = otype
                rules_merged += 1
        else:
            std_index[key] = len(policy.avtab)
            policy.avtab.append(AvtabItem(st, tt, tc, AVTAB_TRANSITION, otype))
            rules_added += 1

    # Clone baseline `shell` allow & xperms-allow rules so standard CLI tools work.
    cloned_from_shell = 0
    if "shell" in type_by_name:
        shell_val = type_by_name["shell"].value
        source_vals = {shell_val}
        logcat, appdomain = type_by_name.get("logcat_exec"), type_by_name.get("appdomain")
        if (
            logcat
            and appdomain
            and "file" in class_map
            and (shell_val, logcat.value, class_map["file"][0], AVTAB_ALLOWED) not in std_index
        ):
            source_vals.add(appdomain.value)
        orig_len = len(policy.avtab)
        for idx in range(orig_len):
            item = policy.avtab[idx]
            if item.source_type not in source_vals:
                continue
            new_tt = hl_type_val if item.target_type == shell_val else item.target_type
            if item.specified == AVTAB_ALLOWED:
                assert isinstance(item.datum, int)
                add_allow(hl_type_val, new_tt, item.target_class, item.datum)
                cloned_from_shell += 1
            elif item.specified == AVTAB_XPERMS_ALLOWED:
                assert isinstance(item.datum, (bytes, bytearray))
                xp_key = (hl_type_val, new_tt, item.target_class, item.specified, item.datum[0], item.datum[1])
                if xp_key not in xp_seen:
                    xp_seen.add(xp_key)
                    policy.avtab.append(
                        AvtabItem(hl_type_val, new_tt, item.target_class, item.specified, bytes(item.datum))
                    )
                    rules_added += 1
                    cloned_from_shell += 1

    def resolve_type(name: str) -> int | None:
        if name == "HL":
            return hl_type_val
        entry = type_by_name.get(name)
        return entry.value if entry is not None else None

    rules = HOSTLINK_ALLOW_RULES
    if serial_type is not None:
        if serial_type not in type_by_name:
            raise ValueError(f"Policy has no type {serial_type!r}")
        rules += (("HL", serial_type, "chr_file", SERIAL_PERMS),)
    if app_replies:
        rules += (("appdomain", "HL", "binder", ("call", "transfer")),)
    if graphics_dumps:
        replies = {"surfaceflinger": ("call", "transfer")}
        for service in ("surfaceflinger", "gpuservice"):
            rules += (
                ("HL", service, "binder", ("call", "transfer")),
                (service, "HL", "binder", replies.get(service, ("transfer",))),
                (service, "HL", "fd", ("use",)),
                (service, "HL", "fifo_file", ("write", "getattr")),
            )

    for src_name, tgt_name, cls_name, perm_names in rules:
        st = resolve_type(src_name)
        tt = resolve_type(tgt_name)
        cinfo = class_map.get(cls_name)
        if st is None or tt is None or cinfo is None:
            rules_skipped += 1
            continue
        tc, pmap = cinfo
        mask = 0
        for pname in perm_names:
            pval = pmap.get(pname)
            if pval is not None:
                mask |= 1 << (pval - 1)
        if mask == 0:
            rules_skipped += 1
            continue
        add_allow(st, tt, tc, mask)

    transitions_added = 0
    for src_name, tgt_name, cls_name, out_name in HOSTLINK_TYPE_TRANSITIONS:
        st = resolve_type(src_name)
        tt = resolve_type(tgt_name)
        ot = resolve_type(out_name)
        cinfo = class_map.get(cls_name)
        if st is None or tt is None or ot is None or cinfo is None:
            rules_skipped += 1
            continue
        add_transition(st, tt, cinfo[0], ot)
        transitions_added += 1

    permissive_bits = policy.permissive_map.bits()
    if hl_bit in permissive_bits:
        raise AssertionError(f"domain {domain_name} must not be permissive")
    if "domain" in type_by_name and (type_by_name["domain"].value - 1) in permissive_bits:
        raise AssertionError("domain attribute must not be permissive")

    policy.validate()

    return {
        "domainName": domain_name,
        "domainTypeVal": hl_type_val,
        "domainUserVal": user_u.value,
        "domainRoleVal": role_r.value,
        "domainContext": f"u:r:{domain_name}:s0",
        "assignedAttributes": assigned_attrs,
        "clonedFromShellRules": cloned_from_shell,
        "rulesAdded": rules_added,
        "rulesMerged": rules_merged,
        "rulesSkipped": rules_skipped,
        "transitionsAdded": transitions_added,
        "constraintsUpdated": constraints_updated,
        "permissiveDomainsCount": len(permissive_bits),
        "enforcingPreserved": True,
    }


def run_self_test(stock_path: Path) -> int:
    raw = stock_path.read_bytes()
    orig_sha = hashlib.sha256(raw).hexdigest()
    pol = SePolicyV30.parse(raw)
    pol.validate()
    reserialized = pol.serialize()
    new_sha = hashlib.sha256(reserialized).hexdigest()
    if len(reserialized) != len(raw) or new_sha != orig_sha:
        print(
            f"FAIL: v30 round-trip mismatch! orig=({len(raw)}B, {orig_sha}) new=({len(reserialized)}B, {new_sha})",
            file=sys.stderr,
        )
        return 1
    print(
        f"PASS: v30 lossless round-trip verified on {stock_path} "
        f"(size={len(raw)} bytes, sha256={orig_sha}, types={pol.types_nprim}, avtab={len(pol.avtab)})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Verify byte-exact v30 parse+serialize identity")
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="Stock v30 binary sepolicy path")
    parser.add_argument("--out", dest="out_path", type=Path, default=None, help="Output hostlinkd v30 binary sepolicy path")
    parser.add_argument("--meta", dest="meta_path", type=Path, default=None, help="Output JSON sidecar metadata path (default: <out>.json)")
    parser.add_argument("--domain", default="hl_guest_worker", help="Scoped worker domain name (default: hl_guest_worker)")
    parser.add_argument("--serial-type", default=None, help="Additional serial port chr_file type label if not serial_device")
    parser.add_argument("--no-app-replies", action="store_true", help="Omit appdomain->worker binder callback rule")
    parser.add_argument("--no-graphics-dumps", action="store_true", help="Omit SurfaceFlinger/gpuservice dump rules")
    args = parser.parse_args()

    if not args.in_path.is_file():
        print(f"error: input policy not found: {args.in_path}", file=sys.stderr)
        return 2

    if args.self_test:
        return run_self_test(args.in_path)

    if args.out_path is None:
        print("error: --out is required unless --self-test is set", file=sys.stderr)
        return 2

    raw = args.in_path.read_bytes()
    stock_sha = hashlib.sha256(raw).hexdigest()
    pol = SePolicyV30.parse(raw)
    if hashlib.sha256(pol.serialize()).hexdigest() != stock_sha:
        print("error: internal v30 round-trip integrity check failed before patching", file=sys.stderr)
        return 1

    patch_info = patch_hostlink_policy(
        pol,
        domain_name=args.domain,
        serial_type=args.serial_type,
        app_replies=not args.no_app_replies,
        graphics_dumps=not args.no_graphics_dumps,
    )
    out_bytes = pol.serialize()
    out_sha = hashlib.sha256(out_bytes).hexdigest()

    reparsed = SePolicyV30.parse(out_bytes)
    reparsed.validate()
    if hashlib.sha256(reparsed.serialize()).hexdigest() != out_sha:
        print("error: generated policy failed re-parse round-trip verification", file=sys.stderr)
        return 1

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_bytes(out_bytes)

    meta_path = args.meta_path if args.meta_path is not None else Path(str(args.out_path) + ".json")
    meta = {
        "schemaVersion": 1,
        "policyVersion": pol.version,
        "stockPath": str(args.in_path),
        "policyPath": str(args.out_path),
        "stockSha256": stock_sha,
        "policySha256": out_sha,
        "stockSize": len(raw),
        "policySize": len(out_bytes),
        "sizeDelta": len(out_bytes) - len(raw),
        "typesNprim": pol.types_nprim,
        "avtabCount": len(pol.avtab),
        **patch_info,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[build-hostlink-sepolicy] wrote {args.out_path} ({len(raw)} -> {len(out_bytes)} bytes, "
        f"delta=+{len(out_bytes) - len(raw)}B, domain={patch_info['domainName']} "
        f"type_val={patch_info['domainTypeVal']}, rules_added={patch_info['rulesAdded']}, "
        f"rules_merged={patch_info['rulesMerged']}, constraints_updated={patch_info['constraintsUpdated']}, "
        f"enforcing_preserved=true)"
    )
    print(f"[build-hostlink-sepolicy] wrote metadata {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
