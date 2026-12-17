"""Synthetic ELF shared objects for the tests (written for this repository; no external tools).

:func:`make_library` lays out a small shared object with a read-only
segment (headers, strings, the dynamic symbol table and the relocation
tables), a code segment (one small function per method) and a writable
data segment (the ``JNINativeMethod`` table and the dynamic table), in
32- or 64-bit, little- or big-endian form.  The table's pointers are stored
the way each relocation packing leaves them: zero in the file for tables
with explicit addends (APS2 RELA, plain RELA), the link-time value for
implicit addends (APS2 REL, RELR, plain REL) and for no relocations at all.
The encoders (:func:`sleb`, :func:`encode_aps2`, :func:`encode_relr`) are
independent of the plugin's decoders.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

DT_NULL, DT_HASH, DT_STRTAB, DT_SYMTAB, DT_RELA, DT_RELASZ, DT_RELAENT, DT_SYMENT = 0, 4, 5, 6, 7, 8, 9, 11
DT_REL, DT_RELSZ, DT_RELENT, DT_RELRSZ, DT_RELR, DT_RELRENT = 17, 18, 19, 35, 36, 37
DT_ANDROID_REL, DT_ANDROID_RELSZ, DT_ANDROID_RELA, DT_ANDROID_RELASZ = 0x6000000F, 0x60000010, 0x60000011, 0x60000012
DT_ANDROID_RELR, DT_ANDROID_RELRSZ, DT_ANDROID_RELRENT = 0x6FFFE000, 0x6FFFE001, 0x6FFFE003

#: machine -> (relative type, absolute pointer type)
KINDS = {183: (1027, 257), 62: (8, 1), 40: (23, 2), 3: (8, 1), 243: (3, 2)}

RO_VADDR = 0x0
TEXT_DELTA = 0x4000
DATA_DELTA = 0x8000


def sleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        done = (value == 0 and not byte & 0x40) or (value == -1 and byte & 0x40)
        out.append(byte if done else byte | 0x80)
        if done:
            return bytes(out)


def uleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def r_info(sym: int, rtype: int, is64: bool) -> int:
    return (sym << 32 | rtype) if is64 else (sym << 8 | rtype)


def encode_aps2(relocs: Sequence[Tuple[int, int, int, int]], rela: bool, is64: bool = True,
                groups: Optional[Sequence[Tuple[int, int]]] = None, initial: int = 0) -> bytes:
    """APS2 bytes for ``(offset, type, sym, addend)`` relocations.

    ``groups`` lists ``(size, flags)``; by default every relocation is its
    own group with flags ``has addend`` (RELA) or 0.  A grouped field must be
    the same for every relocation of the group (offset delta, info, addend
    delta), as the format requires.
    """
    if groups is None:
        groups = [(1, 8 if rela else 0)] * len(relocs)
    out = bytearray(b"APS2")
    out += sleb(len(relocs))
    out += sleb(initial)
    offset, addend, index = initial, 0, 0
    for size, flags in groups:
        chunk = relocs[index:index + size]
        out += sleb(size) + sleb(flags)
        deltas = [o - p for (o, _t, _s, _a), p in zip(chunk, [offset] + [c[0] for c in chunk[:-1]])]
        if flags & 2:
            assert len(set(deltas)) == 1, "a group by offset delta needs one delta"
            out += sleb(deltas[0])
        infos = [r_info(s, t, is64) for _o, t, s, _a in chunk]
        if flags & 1:
            assert len(set(infos)) == 1, "a group by info needs one info"
            out += sleb(infos[0])
        addend_deltas = [a - p for (_o, _t, _s, a), p in zip(chunk, [addend] + [c[3] for c in chunk[:-1]])]
        if flags & 8 and flags & 4:
            assert set(addend_deltas[1:]) <= {0}, "a group by addend has one addend"
            out += sleb(addend_deltas[0])
        if not flags & 8:
            addend = 0
        for (o, t, s, a), delta, info, add_delta in zip(chunk, deltas, infos, addend_deltas):
            if not flags & 2:
                out += sleb(delta)
            if not flags & 1:
                out += sleb(info)
            if rela and flags & 8 and not flags & 4:
                out += sleb(add_delta)
            offset = o
            if flags & 8:
                addend = a
        index += size
    assert index == len(relocs)
    return bytes(out)


def encode_relr(addresses: Sequence[int], ptrsize: int = 8, big_endian: bool = False) -> bytes:
    """RELR words for ``addresses`` (sorted, pointer-aligned)."""
    fmt = (">" if big_endian else "<") + ("Q" if ptrsize == 8 else "I")
    bits = 8 * ptrsize - 1
    words: List[int] = []
    pending = sorted(addresses)
    index = 0
    while index < len(pending):
        base = pending[index]
        words.append(base)
        index += 1
        base += ptrsize
        while index < len(pending):
            bitmap = 0
            while index < len(pending) and pending[index] - base < bits * ptrsize:
                bitmap |= 1 << ((pending[index] - base) // ptrsize)
                index += 1
            if not bitmap:
                break
            words.append(bitmap << 1 | 1)
            base += bits * ptrsize
    return b"".join(struct.pack(fmt, w) for w in words)


@dataclass
class Library:
    data: bytes
    is64: bool
    big_endian: bool
    machine: int
    table: int
    functions: List[int]
    names: List[str]
    signatures: List[str]
    class_name: int
    relocs: List[Tuple[int, int, int, int]] = field(default_factory=list)
    blob: bytes = b""
    record: Optional[int] = None
    symbol_value: int = 0

    @property
    def ptrsize(self) -> int:
        return 8 if self.is64 else 4

    def read(self, offset: int, size: int) -> bytes:
        return self.data[offset:offset + size]


DEFAULT_METHODS = (("add", "(II)I"), ("echo", "(Ljava/lang/String;)Ljava/lang/String;"), ("mix", "(JD)J"))


def make_library(*, is64: bool = True, big_endian: bool = False, machine: int = 183, packing: str = "aps2-rela",
                 methods: Sequence[Tuple[str, str]] = DEFAULT_METHODS, thumb: bool = False,
                 class_name: str = "com/example/jni/Native", abs_symbol: bool = False, undefined_symbol: bool = False,
                 record: bool = False, extra_dynamic: Sequence[Tuple[int, int]] = (), hash_table: bool = True,
                 groups: Optional[Sequence[Tuple[int, int]]] = None) -> Library:
    """A shared object with one method table relocated as ``packing`` says.

    ``packing``: ``aps2-rela``, ``aps2-rel``, ``relr``, ``android-relr``,
    ``rela``, ``rel`` or ``none``.  ``abs_symbol`` relocates the first
    function pointer with an absolute relocation against a defined dynamic
    symbol, ``undefined_symbol`` adds one against an undefined symbol (to a
    slot outside the table).  ``record`` adds a ``[className][table]`` pair.
    """
    ptr = 8 if is64 else 4
    order = ">" if big_endian else "<"
    word = order + ("Q" if is64 else "I")
    relative, absolute = KINDS.get(machine, (0, 0))
    if machine == 243 and not is64:
        absolute = 1  # R_RISCV_32
    ehsize, phentsize = (64, 56) if is64 else (52, 32)
    phnum = 4
    # -- read-only segment: headers, strings, dynsym, hash, relocations
    ro = bytearray(ehsize + phnum * phentsize)
    strings: Dict[str, int] = {}

    def add_string(text: str) -> int:
        if text not in strings:
            strings[text] = len(ro)
            ro.extend(text.encode("utf-8") + b"\0")
        return strings[text]

    name_at = [add_string(name) for name, _sig in methods]
    sig_at = [add_string(sig) for _name, sig in methods]
    class_at = add_string(class_name)
    dynstr = len(ro)
    ro.extend(b"\0JNI_OnLoad\0imported_thing\0")
    while len(ro) % 8:
        ro.append(0)
    symtab = len(ro)
    syment = 24 if is64 else 16
    text_off = 0x1000
    text_vaddr = text_off + TEXT_DELTA
    functions = [text_vaddr + 0x20 * i for i in range(len(methods))]
    symbol_value = text_vaddr + 0x200
    # null, a defined function symbol (JNI_OnLoad), an undefined symbol
    syms = [(0, 0, 0, 0), (1, symbol_value, 0x12, 5), (12, 0, 0x12, 0)]
    for name, value, info, shndx in syms:
        if is64:
            ro.extend(struct.pack(order + "IBBHQQ", name, info, 0, shndx, value, 0))
        else:
            ro.extend(struct.pack(order + "IIIBBH", name, value, 0, info, 0, shndx))
    hash_at = len(ro)
    if hash_table:
        ro.extend(struct.pack(order + "IIII", 1, len(syms), 0, 0) + b"\0" * 4 * len(syms))
    while len(ro) % 8:
        ro.append(0)
    reloc_at = len(ro)
    # -- data segment layout (addresses only; filled below)
    data_off = 0x2000
    data_vaddr = data_off + DATA_DELTA
    table = data_vaddr
    count = len(methods)
    record_at = table + 3 * ptr * count if record else None
    extra_slot = (record_at + 2 * ptr) if record else table + 3 * ptr * count
    dyn_at = extra_slot + ptr
    targets: List[Tuple[int, int]] = []  # (slot, value)
    for index in range(count):
        fn = functions[index] | (1 if thumb else 0)
        targets += [(table + 3 * ptr * index, name_at[index]), (table + 3 * ptr * index + ptr, sig_at[index]),
                    (table + 3 * ptr * index + 2 * ptr, fn)]
    if record:
        targets += [(record_at, class_at), (record_at + ptr, table)]
    relocs: List[Tuple[int, int, int, int]] = []
    for slot, value in targets:
        relocs.append((slot, relative, 0, value))
    in_file = {slot: value for slot, value in targets}
    expected = list(functions)
    if abs_symbol:  # entry 0's function pointer: S + A with S = the defined symbol and A = 0x10
        slot = table + 2 * ptr
        relocs[2] = (slot, absolute, 1, 0x10)
        in_file[slot] = 0x10 if packing != "none" else symbol_value + 0x10
        expected[0] = symbol_value + 0x10
    if undefined_symbol:
        relocs.append((extra_slot, absolute, 2, 0))
        in_file[extra_slot] = 0
    explicit = packing in ("aps2-rela", "rela")
    dynamic: List[Tuple[int, int]] = [(DT_SYMTAB, symtab), (DT_SYMENT, syment), (DT_STRTAB, dynstr)]
    if hash_table:
        dynamic.append((DT_HASH, hash_at))
    blob = b""
    if packing in ("aps2-rela", "aps2-rel"):
        blob = encode_aps2(relocs, packing == "aps2-rela", is64, groups)
        tag, size_tag = (DT_ANDROID_RELA, DT_ANDROID_RELASZ) if packing == "aps2-rela" else \
            (DT_ANDROID_REL, DT_ANDROID_RELSZ)
        dynamic += [(tag, reloc_at), (size_tag, len(blob))]
    elif packing in ("relr", "android-relr"):
        rel_only = [r for r in relocs if r[1] == relative]
        blob = encode_relr([r[0] for r in rel_only], ptr, big_endian)
        if packing == "relr":
            dynamic += [(DT_RELR, reloc_at), (DT_RELRSZ, len(blob)), (DT_RELRENT, ptr)]
        else:
            dynamic += [(DT_ANDROID_RELR, reloc_at), (DT_ANDROID_RELRSZ, len(blob)), (DT_ANDROID_RELRENT, ptr)]
        others = [r for r in relocs if r[1] != relative]
        if others:  # absolute relocations go to a plain REL(A) table after the RELR words
            plain = b"".join(_plain(r, False, is64, order) for r in others)
            dynamic += [(DT_REL, reloc_at + len(blob)), (DT_RELSZ, len(plain)), (DT_RELENT, 2 * ptr)]
            blob += plain
    elif packing in ("rela", "rel"):
        blob = b"".join(_plain(r, packing == "rela", is64, order) for r in relocs)
        if packing == "rela":
            dynamic += [(DT_RELA, reloc_at), (DT_RELASZ, len(blob)), (DT_RELAENT, 3 * ptr)]
        else:
            dynamic += [(DT_REL, reloc_at), (DT_RELSZ, len(blob)), (DT_RELENT, 2 * ptr)]
    ro.extend(blob)
    dynamic += list(extra_dynamic)
    dynamic.append((DT_NULL, 0))
    # -- code segment
    text = bytearray(0x400)
    # -- data segment
    data = bytearray(dyn_at - data_vaddr)
    if not explicit:
        for slot, value in in_file.items():
            struct.pack_into(word, data, slot - data_vaddr, value)
    for tag, value in dynamic:
        data.extend(struct.pack(order + word[1] * 2, tag, value))
    # -- file
    out = bytearray(ro)
    out.extend(b"\0" * (text_off - len(out)))
    out.extend(text)
    out.extend(b"\0" * (data_off - len(out)))
    out.extend(data)
    elf_class = 2 if is64 else 1
    ident = b"\x7fELF" + bytes([elf_class, 2 if big_endian else 1, 1]) + b"\0" * 9
    if is64:
        header = struct.pack(order + "HHIQQQIHHHHHH", 3, machine, 1, 0, ehsize, 0, 0, ehsize, phentsize, phnum,
                             0, 0, 0)
    else:
        header = struct.pack(order + "HHIIIIIHHHHHH", 3, machine, 1, 0, ehsize, 0, 0, ehsize, phentsize, phnum,
                             0, 0, 0)
    out[0:ehsize] = ident + header
    phdrs = [(1, 4, 0, RO_VADDR, len(ro), len(ro)), (1, 5, text_off, text_vaddr, len(text), len(text)),
             (1, 6, data_off, data_vaddr, len(data), len(data) + 0x100),
             (2, 6, data_off + dyn_at - data_vaddr, dyn_at, len(dynamic) * 2 * ptr, len(dynamic) * 2 * ptr)]
    for index, (p_type, flags, offset, vaddr, filesz, memsz) in enumerate(phdrs):
        at = ehsize + index * phentsize
        if is64:
            out[at:at + phentsize] = struct.pack(order + "IIQQQQQQ", p_type, flags, offset, vaddr, vaddr, filesz,
                                                 memsz, 0x1000)
        else:
            out[at:at + phentsize] = struct.pack(order + "IIIIIIII", p_type, offset, vaddr, vaddr, filesz, memsz,
                                                 flags, 0x1000)
    return Library(bytes(out), is64, big_endian, machine, table, expected, [n for n, _s in methods],
                   [s for _n, s in methods], class_at, relocs, blob, record_at, symbol_value)


def _plain(reloc: Tuple[int, int, int, int], rela: bool, is64: bool, order: str) -> bytes:
    offset, rtype, sym, addend = reloc
    info = r_info(sym, rtype, is64)
    if is64:
        return struct.pack(order + ("QQq" if rela else "QQ"), offset, info, *((addend,) if rela else ()))
    return struct.pack(order + ("IIi" if rela else "II"), offset, info, *((addend,) if rela else ()))


def phdr_offset(lib: Library) -> int:
    return 64 if lib.is64 else 52


def patch(data: bytes, offset: int, value: bytes) -> bytes:
    out = bytearray(data)
    out[offset:offset + len(value)] = value
    return bytes(out)


# --------------------------------------------------------------------------- memory images without a file

STRINGS = 0x1000
CODE = 0x2000
DATA = 0x3000


def table_image(entries: Sequence[Tuple[str, str, int]], *, ptrsize: int = 8, big_endian: bool = False,
                thumb: bool = False, strings_in_code: bool = False, data_prefix: int = 0, extra_strings=(),
                trailing: Sequence[int] = (), overlay=None):
    """A :class:`MemoryImage` with strings, code and one table of ``(name, signature, code offset)`` entries.

    The table starts ``data_prefix`` pointer slots into the data region and
    is followed by the ``trailing`` pointer values.  Returns ``(image, table
    address, {text: string address})``.
    """
    from jni_natives.core.memory import MemoryImage, Region

    order = ">" if big_endian else "<"
    fmt = order + ("Q" if ptrsize == 8 else "I")
    base = CODE + 0x800 if strings_in_code else STRINGS
    blob = bytearray()
    where: Dict[str, int] = {}
    for text in [n for n, _s, _f in entries] + [s for _n, s, _f in entries] + list(extra_strings):
        if text not in where:
            where[text] = base + len(blob)
            raw = text if isinstance(text, bytes) else text.encode("utf-8")
            blob.extend(raw + b"\0")
    slots: List[int] = [0] * data_prefix
    for name, sig, fn in entries:
        slots += [where[name], where[sig], CODE + fn]
    slots += list(trailing)
    data = b"".join(struct.pack(fmt, value & ((1 << (8 * ptrsize)) - 1)) for value in slots)
    code = bytearray(0x800)
    if strings_in_code:
        code.extend(blob)
        regions = [Region(CODE, bytes(code), "code", True, False, True), Region(DATA, data, "data", True, True)]
    else:
        regions = [Region(STRINGS, bytes(blob), "strings"), Region(CODE, bytes(code), "code", True, False, True),
                   Region(DATA, data, "data", True, True)]
    image = MemoryImage(regions, ptrsize=ptrsize, big_endian=big_endian, overlay=overlay, thumb=thumb)
    return image, DATA + data_prefix * ptrsize, where
