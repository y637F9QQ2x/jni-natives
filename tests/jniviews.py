"""Fake Binary Ninja views for the adapter and plugin tests (written for this repository).

:func:`view_from_elf` maps an ELF file into a fake view the way Binary
Ninja's ELF loader does (segments with their file-backed length, sections
from the section headers when there are any, a raw parent view, a rebased
image base) and can apply relocations the way a loader would, to model a
view that already holds the relocated values.  :class:`IL` builds Medium
Level IL in normal and SSA form for the call shapes the adapter reads.
"""

from __future__ import annotations

import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import binaryninja as bn

from jni_natives.core import elf as core_elf
from jni_natives.core.model import Reloc
from jni_natives.core.relocs import decode_aps2, decode_rel_table, decode_relr

ARCHES = {183: ("aarch64", 8), 62: ("x86_64", 8), 40: ("armv7", 4), 3: ("x86", 4), 243: ("rv64gc", 8)}
SEMANTICS = {".text": bn.SectionSemantics.ReadOnlyCodeSectionSemantics,
             ".plt": bn.SectionSemantics.ReadOnlyCodeSectionSemantics,
             ".rodata": bn.SectionSemantics.ReadOnlyDataSectionSemantics,
             ".data.rel.ro": bn.SectionSemantics.ReadOnlyDataSectionSemantics,
             ".data": bn.SectionSemantics.ReadWriteDataSectionSemantics}


def platform_for(machine: int, is64: bool, big_endian: bool = False) -> Tuple[bn.Architecture, bn.Platform]:
    name, size = ARCHES.get(machine, ("unknown", 8 if is64 else 4))
    endian = bn.Endianness.BigEndian if big_endian else bn.Endianness.LittleEndian
    arch = bn.Architecture(name, size, endian)
    if machine == 40:
        thumb = bn.Platform("linux-thumb2", bn.Architecture("thumb2", 4, endian))
        return arch, bn.Platform("linux-armv7", arch, thumb)
    return arch, bn.Platform(f"linux-{name}", arch)


def _sections(data: bytes, is64: bool, order: str, delta: int) -> List[bn.Section]:
    try:
        if is64:
            shoff = struct.unpack_from(order + "Q", data, 0x28)[0]
            shentsize, shnum, shstrndx = struct.unpack_from(order + "HHH", data, 0x3A)
        else:
            shoff = struct.unpack_from(order + "I", data, 0x20)[0]
            shentsize, shnum, shstrndx = struct.unpack_from(order + "HHH", data, 0x2E)
        if not shoff or not shnum:
            return []
        headers = []
        for index in range(shnum):
            at = shoff + index * shentsize
            if is64:
                name, _type, flags, addr, offset, size = struct.unpack_from(order + "IIQQQQ", data, at)
            else:
                name, _type, flags, addr, offset, size = struct.unpack_from(order + "IIIIII", data, at)
            headers.append((name, flags, addr, offset, size))
        strtab = headers[shstrndx][3]
        out = []
        for name, flags, addr, _offset, size in headers:
            if not flags & 2 or not size:  # SHF_ALLOC
                continue
            end = data.index(b"\0", strtab + name)
            text = data[strtab + name:end].decode("ascii")
            semantics = SEMANTICS.get(text, bn.SectionSemantics.ReadOnlyCodeSectionSemantics if flags & 4 else
                                      bn.SectionSemantics.DefaultSectionSemantics)
            out.append(bn.Section(text, addr + delta, size, semantics))
        return out
    except (struct.error, ValueError, IndexError):
        return []


def view_from_elf(data: bytes, *, delta: int = 0, applied: Sequence[str] = (), sections: bool = True,
                  filename: str = "libnative.so", raw: bool = True) -> bn.BinaryView:
    """A fake ELF view of ``data`` loaded ``delta`` above its link address.

    ``applied`` lists relocation kinds the "loader" applied to the view's
    bytes: ``RELA``/``REL`` (what Binary Ninja's ELF loader does), and
    ``APS2 RELA``, ``APS2 REL``, ``RELR``, ``Android RELR`` (what another
    tool may have done).
    """
    read = lambda offset, size: data[offset:offset + size]  # noqa: E731
    info = core_elf.parse_elf(read, len(data))
    order = ">" if info.big_endian else "<"
    ptr = info.ptrsize
    start = min(s.vaddr for s in info.loads) + delta
    end = max(s.vaddr + s.memsz for s in info.loads) + delta
    memory = bytearray(end - start)
    segments = []
    for segment in info.loads:
        chunk = data[segment.offset:segment.offset + segment.filesz]
        at = segment.vaddr + delta - start
        memory[at:at + len(chunk)] = chunk
        flags = bn.SegmentFlag.SegmentReadable
        if segment.flags & 1:
            flags |= bn.SegmentFlag.SegmentExecutable
        if segment.flags & 2:
            flags |= bn.SegmentFlag.SegmentWritable
        segments.append(bn.Segment(segment.vaddr + delta, segment.memsz, flags, segment.filesz))
    word = order + ("Q" if ptr == 8 else "I")
    mask = (1 << (8 * ptr)) - 1
    blobs, _notes = core_elf.packed_blobs(info, read)
    relative = {183: 1027, 62: 8, 40: 23, 3: 8, 243: 3}.get(info.machine)
    for blob in blobs:
        if blob.kind not in applied:
            continue
        if blob.kind == "APS2 RELA" or blob.kind == "APS2 REL":
            relocs = list(decode_aps2(blob.data, blob.kind == "APS2 RELA", info.is64))
        elif blob.kind in ("RELA", "REL"):
            relocs = list(decode_rel_table(blob.data, blob.kind == "RELA", info.is64, info.big_endian))
        else:
            relocs = [Reloc(a, relative or 0, 0, 0) for a in decode_relr(blob.data, ptr, info.big_endian)]
        for reloc in relocs:
            if reloc.rtype != relative:
                continue
            at = reloc.offset + delta - start
            if not 0 <= at <= len(memory) - ptr:
                continue
            if blob.kind in ("RELA", "APS2 RELA"):
                value = reloc.addend + delta
            else:
                value = struct.unpack_from(word, memory, at)[0] + delta
            struct.pack_into(word, memory, at, value & mask)
    arch, platform = platform_for(info.machine, info.is64, info.big_endian)
    parent = bn.BinaryView(data, start=0, view_type="Raw", filename=filename) if raw else None
    found = _sections(data, info.is64, order, delta) if sections else []
    view = bn.BinaryView(bytes(memory), start=start, arch=arch, platform=platform, segments=segments,
                         sections=found, view_type="ELF", filename=filename, parent_view=parent,
                         image_base=info.link_base + delta, original_image_base=info.link_base)
    return view


def define_symbols(view: bn.BinaryView, symbols: Iterable[Tuple[bn.SymbolType, int, str]]) -> None:
    for kind, address, name in symbols:
        view.define_auto_symbol(bn.CoreSymbol(kind, address, name, auto=True))


# --------------------------------------------------------------------------- Medium Level IL


Op = bn.MediumLevelILOperation


class IL:
    """Builds the MLIL (and its SSA form) of one fake function.

    Expressions are built in SSA form; :meth:`call` adds a non-SSA call
    instruction linked to its SSA form, which is what the adapter iterates.
    """

    def __init__(self, view: bn.BinaryView, start: int, params: Sequence[str] = ()) -> None:
        self.view = view
        self.func = view.get_function_at(start) or view.add_fake_function(start)
        self.ssa_function = bn.MediumLevelILFunction(self.func)
        self.mlil = bn.MediumLevelILFunction(self.func, ssa=self.ssa_function)
        self.func.mlil_function = self.mlil
        self.vars: Dict[str, bn.Variable] = {}
        self.versions: Dict[str, int] = {}
        for name in params:
            self.func.params.append(self.var(name))
        self.address = start

    def var(self, name: str) -> bn.Variable:
        if name not in self.vars:
            self.vars[name] = bn.Variable(self.func, name)
        return self.vars[name]

    def ssa(self, name: str, version: int = 0) -> bn.SSAVariable:
        return bn.SSAVariable(self.var(name), version)

    def next_ssa(self, name: str) -> bn.SSAVariable:
        self.versions[name] = self.versions.get(name, 0) + 1
        return self.ssa(name, self.versions[name])

    # -- expressions
    def const(self, value: int) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_CONST, self.address, constant=value)

    def const_ptr(self, value: int) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_CONST_PTR, self.address, constant=value)

    def imported(self, value: int) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_IMPORT, self.address, constant=value)

    def extern(self, value: int, offset: int = 0) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_EXTERN_PTR, self.address, constant=value, offset=offset)

    def use(self, name: str, version: Optional[int] = None) -> bn.MediumLevelILInstruction:
        version = self.versions.get(name, 0) if version is None else version
        return bn.MediumLevelILInstruction(Op.MLIL_VAR_SSA, self.address, src=self.ssa(name, version))

    def load(self, src) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_LOAD_SSA, self.address, src=src)

    def load_struct(self, src, offset: int) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_LOAD_STRUCT_SSA, self.address, src=src, offset=offset)

    def add(self, left, right) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_ADD, self.address, left=left, right=right)

    def zx(self, src) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(Op.MLIL_ZX, self.address, src=src)

    # -- statements
    def set(self, name: str, src) -> bn.SSAVariable:
        """``name = src`` (a new SSA version of ``name``)."""
        target = self.next_ssa(name)
        self.ssa_function.definitions[target] = bn.MediumLevelILInstruction(Op.MLIL_SET_VAR_SSA, self.address,
                                                                            dest=target, src=src)
        self.address += 4
        return target

    def phi(self, name: str) -> bn.SSAVariable:
        target = self.next_ssa(name)
        self.ssa_function.definitions[target] = bn.MediumLevelILInstruction(Op.MLIL_VAR_PHI, self.address,
                                                                            dest=target, src=[])
        return target

    def call(self, dest, params: Sequence, output: Optional[str] = None, site: Optional[int] = None,
             untyped: bool = False) -> int:
        """A call; ``output`` names the variable that receives the result.  Returns the call's address."""
        address = self.address if site is None else site
        outputs = [self.next_ssa(output)] if output else []
        ssa_call = bn.MediumLevelILInstruction(Op.MLIL_CALL_UNTYPED_SSA if untyped else Op.MLIL_CALL_SSA, address,
                                               output=outputs, dest=dest, params=list(params))
        call = bn.MediumLevelILInstruction(Op.MLIL_CALL_UNTYPED if untyped else Op.MLIL_CALL, address,
                                           output=[o.var for o in outputs], dest=dest, params=list(params))
        call._ssa = ssa_call
        for target in outputs:
            self.ssa_function.definitions[target] = ssa_call
        self.mlil._instructions.append(call)
        self.address = address + 4
        return address

    def env_fn(self, env: str, slot: int, ptrsize: int = 8, form: str = "struct"):
        """``(*env)->slot`` as the call target: ``struct`` (LOAD_STRUCT), ``add`` (LOAD(ADD)) or ``register``."""
        table = self.set("fns", self.load(self.use(env, 0)))
        offset = slot * ptrsize
        if form == "struct":
            return self.load_struct(self.use(table.var.name, table.version), offset)
        loaded = self.load(self.add(self.use(table.var.name, table.version), self.const(offset)))
        if form == "add":
            return loaded
        register = self.set("fp", loaded)
        return self.use(register.var.name, register.version)


def onload_registration(view: bn.BinaryView, start: int, class_string: int, table: int, count: int, *,
                        ptrsize: int = 8, form: str = "struct", global_ref: bool = False) -> Tuple[IL, int]:
    """``JNI_OnLoad``-style code: ``cls = FindClass(env, name); RegisterNatives(env, cls, table, count)``."""
    il = IL(view, start, ("env",))
    find = il.env_fn("env", 6, ptrsize, "struct")
    il.call(find, [il.use("env", 0), il.const_ptr(class_string)], output="cls")
    clazz = il.use("cls")
    if global_ref:
        ref = il.env_fn("env", 21, ptrsize, "struct")
        il.call(ref, [il.use("env", 0), clazz], output="gcls")
        clazz = il.use("gcls")
    target = il.env_fn("env", 215, ptrsize, form)
    site = il.call(target, [il.use("env", 0), clazz, il.const_ptr(table), il.const(count)])
    return il, site
