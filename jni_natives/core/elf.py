"""The parts of an ELF file the relocation overlay needs, from the program headers only.

Section headers are never read (protected libraries often strip or forge
them).  The file is reached through ``read_cb(offset, size)``, which returns
at most ``size`` bytes (fewer at the end of the file); every size and offset
taken from the file is checked against the file size and against hard caps
before it is used.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from operator import attrgetter
from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from .errors import LimitError, ParseError
from .memory import MemoryImage
from .model import Region
from .reader import ByteReader

__all__ = [
    "DT", "ElfInfo", "MACHINES", "MAX_BLOB", "MAX_DYNAMIC", "MAX_IMAGE", "MAX_PHNUM", "PackedBlob", "Segment",
    "dynsym_count", "dynsym_value", "image_limit", "map_image", "packed_blobs", "parse_elf", "read_exact",
    "vaddr_to_offset",
]

ReadCallback = Callable[[int, int], bytes]

MAX_PHNUM = 4096
#: Dynamic entries read at most (the table ends at ``DT_NULL``; like the loaders, ``p_filesz`` is not a bound).
MAX_DYNAMIC = 65536
#: Dynamic entries read per call of the read callback.
DYNAMIC_CHUNK = 512
#: Largest relocation blob read (DT_*SZ values above it are refused).
MAX_BLOB = 64 << 20
#: Most bytes :func:`map_image` maps (see :func:`image_limit`; overlapping segments may map one file byte twice).
MAX_IMAGE = 512 << 20
#: Segments :func:`vaddr_to_offset` looks back over when segments overlap.
OVERLAP_LOOKBACK = 16
_VADDR = attrgetter("vaddr")

PT_LOAD = 1
PT_DYNAMIC = 2

#: Dynamic tags the overlay reads.
DT = MappingProxyType({
    "NULL": 0, "HASH": 4, "STRTAB": 5, "SYMTAB": 6, "RELA": 7, "RELASZ": 8, "RELAENT": 9, "SYMENT": 11,
    "REL": 17, "RELSZ": 18, "RELENT": 19, "RELRSZ": 35, "RELR": 36, "RELRENT": 37,
    "ANDROID_REL": 0x6000000F, "ANDROID_RELSZ": 0x60000010, "ANDROID_RELA": 0x60000011,
    "ANDROID_RELASZ": 0x60000012, "ANDROID_RELR": 0x6FFFE000, "ANDROID_RELRSZ": 0x6FFFE001,
    "ANDROID_RELRENT": 0x6FFFE003,
})

#: e_machine values with relocation support.
MACHINES = MappingProxyType({3: "i386", 40: "arm", 62: "x86_64", 183: "aarch64", 243: "riscv"})


@dataclass(frozen=True, slots=True)
class Segment:
    """A ``PT_LOAD`` program header."""

    vaddr: int
    offset: int
    filesz: int
    memsz: int
    flags: int
    align: int


@dataclass(frozen=True, slots=True)
class ElfInfo:
    is64: bool
    big_endian: bool
    machine: int
    elf_type: int
    loads: Tuple[Segment, ...]
    dynamic: Mapping[int, int]
    file_size: int
    notes: Tuple[str, ...] = ()

    @property
    def ptrsize(self) -> int:
        return 8 if self.is64 else 4

    @property
    def link_base(self) -> int:
        """The lowest ``PT_LOAD`` address, aligned down to its page (0 for most shared objects)."""
        if not self.loads:
            return 0
        first = min(self.loads, key=lambda s: s.vaddr)
        align = first.align if first.align > 0 and not first.align & (first.align - 1) else 1
        return first.vaddr - first.vaddr % align

    @property
    def machine_name(self) -> str:
        return MACHINES.get(self.machine, f"machine {self.machine}")


@dataclass(frozen=True, slots=True)
class PackedBlob:
    """A relocation table in the file: ``kind`` is ``APS2 REL``, ``APS2 RELA``, ``RELR``, ``Android RELR``,
    ``RELA`` or ``REL`` (the last two are listed only; the view's loader applies them)."""

    kind: str
    vaddr: int
    data: bytes
    entsize: int = 0


def read_exact(read_cb: ReadCallback, offset: int, size: int, file_size: int) -> bytes:
    """``size`` bytes at ``offset`` of the file, or :class:`ParseError`."""
    if offset < 0 or size < 0 or offset + size > file_size:
        raise ParseError(f"{size} bytes at file offset {offset:#x} are outside the file", offset)
    try:
        data = read_cb(offset, size)
    except Exception as exc:  # a failing callback is bad input, not a crash
        raise ParseError(f"could not read the file: {exc}", offset) from None
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) != size:
        raise ParseError(f"short read of {size} bytes", offset)
    return bytes(data)


def parse_elf(read_cb: ReadCallback, file_size: int) -> ElfInfo:
    """Read the ELF header, the program headers and ``PT_DYNAMIC``."""
    if not isinstance(file_size, int) or file_size < 0:
        raise ValueError("file_size must be a non-negative int")
    if file_size < 52:
        raise ParseError("file too small for an ELF header", 0)
    ident = read_exact(read_cb, 0, 16, file_size)
    if ident[:4] != b"\x7fELF":
        raise ParseError("not an ELF file", 0)
    if ident[4] not in (1, 2):
        raise ParseError(f"unknown ELF class {ident[4]}", 4)
    if ident[5] not in (1, 2):
        raise ParseError(f"unknown ELF data encoding {ident[5]}", 5)
    is64 = ident[4] == 2
    big = ident[5] == 2
    size = 64 if is64 else 52
    header = ByteReader(read_exact(read_cb, 0, min(size, file_size), file_size), 16, big_endian=big)
    elf_type = header.u16()
    machine = header.u16()
    header.u32()  # e_version
    word = 8 if is64 else 4
    header.word(word)  # e_entry
    phoff = header.word(word)
    header.word(word)  # e_shoff (never used)
    header.u32()  # e_flags
    header.u16()  # e_ehsize
    phentsize = header.u16()
    phnum = header.u16()
    expected = 56 if is64 else 32
    if phnum and phentsize != expected:
        raise ParseError(f"program header size {phentsize} does not match the ELF class", 0)
    if phnum > MAX_PHNUM:
        raise LimitError(f"{phnum} program headers (at most {MAX_PHNUM})", 0)
    if phnum and (phoff > file_size or phnum * expected > file_size - phoff):
        raise ParseError("program headers outside the file", phoff)
    table = ByteReader(read_exact(read_cb, phoff, phnum * expected, file_size) if phnum else b"", big_endian=big,
                       base=phoff)
    loads: List[Segment] = []
    dynamic_at: Optional[Tuple[int, int, int]] = None
    for _ in range(phnum):
        p_type = table.u32()
        if is64:
            flags = table.u32()
            offset, vaddr, _paddr, filesz, memsz, align = (table.u64() for _i in range(6))
        else:
            offset, vaddr, _paddr, filesz, memsz, flags, align = (table.u32() for _i in range(7))
        if p_type == PT_LOAD:
            if filesz > memsz or offset + filesz > file_size:
                filesz = max(0, min(filesz, memsz, file_size - offset)) if offset <= file_size else 0
            loads.append(Segment(vaddr, offset, filesz, memsz, flags, align))
        elif p_type == PT_DYNAMIC and dynamic_at is None:
            dynamic_at = (offset, vaddr, filesz)
    loads.sort(key=_VADDR)
    dynamic: Dict[int, int] = {}
    notes: List[str] = []
    if dynamic_at is not None:
        _dynamic_section(read_cb, tuple(loads), file_size, dynamic_at, word, big, dynamic, notes)
    return ElfInfo(is64, big, machine, elf_type, tuple(loads), MappingProxyType(dynamic), file_size, tuple(notes))


def _dynamic_section(read_cb: ReadCallback, loads: Tuple[Segment, ...], file_size: int,
                     header: Tuple[int, int, int], word: int, big: bool, dynamic: Dict[int, int],
                     notes: List[str]) -> None:
    """Read the dynamic array the way bionic and glibc find it: at ``p_vaddr`` (through the ``PT_LOAD``
    segments), up to ``DT_NULL``.

    ``p_offset`` is used only when ``p_vaddr`` is not file-backed, and
    ``p_filesz`` bounds nothing (the loaders ignore both): the array is read
    up to the file-backed end of its segment (or of the file) and at most
    :data:`MAX_DYNAMIC` entries.  A ``p_filesz`` or ``p_offset`` that
    disagrees with what was read is noted.
    """
    p_offset, p_vaddr, p_filesz = header
    entsize = 2 * word
    span = _file_span(loads, file_size, p_vaddr, entsize)
    if span is not None:
        offset, end = span
    elif p_offset < file_size:
        offset, end = p_offset, file_size
    else:
        return
    # what p_filesz claims, kept as the note always said it (the array is read up to DT_NULL regardless)
    claimed = min(p_filesz, max(0, file_size - p_offset)) // entsize if p_offset < file_size else 0
    count = max(0, end - offset) // entsize
    if claimed > MAX_DYNAMIC:
        notes.append(f"PT_DYNAMIC claims {claimed} entries; at most {MAX_DYNAMIC} were read")
    count = min(count, MAX_DYNAMIC)
    read, ended, repeated = _read_dynamic(read_cb, offset, count, word, big, file_size, dynamic)
    if not ended and read == MAX_DYNAMIC and claimed <= MAX_DYNAMIC:
        notes.append(f"PT_DYNAMIC has no DT_NULL in its first {MAX_DYNAMIC} entries; at most {MAX_DYNAMIC} were read")
    if span is not None and offset != p_offset:
        notes.append(f"PT_DYNAMIC's p_offset {p_offset:#x} is not the file offset {offset:#x} of its address "
                     f"{p_vaddr:#x}; the array at the address was read, as the loaders do")
    if read * entsize > p_filesz:
        notes.append(f"PT_DYNAMIC's p_filesz ({p_filesz} bytes) covers fewer than the {read} entries read; the "
                     "array was read up to DT_NULL, as the loaders do")
    if repeated:
        names = ", ".join(f"DT_{_DT_NAMES[tag]}" for tag in sorted(repeated))
        notes.append(f"dynamic tags that appear more than once (the last value is used, as the loaders do): {names}")


#: Dynamic tag value -> name, for the tags the overlay reads.
_DT_NAMES = MappingProxyType({value: name for name, value in DT.items() if name != "NULL"})


def _read_dynamic(read_cb: ReadCallback, offset: int, count: int, word: int, big: bool, file_size: int,
                  dynamic: Dict[int, int]) -> Tuple[int, bool, frozenset]:
    """Read at most ``count`` dynamic entries at ``offset``, in chunks, up to ``DT_NULL``.

    A tag that appears more than once keeps its last value (bionic's
    ``prelink_image`` and glibc's ``elf_get_dynamic_info`` assign each entry
    in turn).  Returns the number of entries read (``DT_NULL`` included),
    whether ``DT_NULL`` ended them, and the tags of :data:`DT` that appeared
    more than once.
    """
    entsize = 2 * word
    done = 0
    repeated = set()
    while done < count:
        chunk = min(DYNAMIC_CHUNK, count - done)
        at = offset + done * entsize
        entries = ByteReader(read_exact(read_cb, at, chunk * entsize, file_size), big_endian=big, base=at)
        for position in range(chunk):
            tag = entries.word(word)
            value = entries.word(word)
            if tag == DT["NULL"]:
                return done + position + 1, True, frozenset(repeated)
            if tag in dynamic and tag in _DT_NAMES:
                repeated.add(tag)
            dynamic[tag] = value
        done += chunk
    return done, False, frozenset(repeated)


def _file_span(loads: Tuple[Segment, ...], file_size: int, vaddr: int, size: int) -> Optional[Tuple[int, int]]:
    """``(file offset of vaddr, file offset where its segment's file-backed bytes end)`` when one ``PT_LOAD``
    maps ``[vaddr, vaddr + size)`` from the file (see :func:`vaddr_to_offset`)."""
    if size < 0:
        return None
    index = bisect.bisect_right(loads, vaddr, key=_VADDR) - 1
    for position in range(index, max(-1, index - OVERLAP_LOOKBACK), -1):
        segment = loads[position]
        if vaddr + size <= segment.vaddr + segment.filesz:
            offset = segment.offset + vaddr - segment.vaddr
            if offset + size <= file_size:
                return offset, min(segment.offset + segment.filesz, file_size)
    return None


def vaddr_to_offset(info: ElfInfo, vaddr: int, size: int = 1) -> Optional[int]:
    """The file offset of ``[vaddr, vaddr + size)`` when one ``PT_LOAD`` maps it from the file.

    A binary search over the segments (sorted by address) finds the closest
    one; when segments overlap, at most :data:`OVERLAP_LOOKBACK` earlier ones
    are tried as well.
    """
    span = _file_span(info.loads, info.file_size, vaddr, size)
    return span[0] if span is not None else None


def _blob(info: ElfInfo, read_cb: ReadCallback, kind: str, addr_tag: str, size_tag: str,
          entsize: int = 0) -> Tuple[Optional[PackedBlob], Optional[str]]:
    addr = info.dynamic.get(DT[addr_tag])
    size = info.dynamic.get(DT[size_tag])
    if addr is None:
        return None, None
    if size is None:
        return None, f"{kind}: DT_{addr_tag} without DT_{size_tag}"
    if size > MAX_BLOB:
        return None, f"{kind}: {size} bytes is more than the {MAX_BLOB >> 20} MiB limit"
    offset = vaddr_to_offset(info, addr, size)
    if offset is None:
        return None, f"{kind}: the table at {addr:#x} ({size} bytes) is not mapped from the file"
    try:
        return PackedBlob(kind, addr, read_exact(read_cb, offset, size, info.file_size), entsize), None
    except ParseError as exc:
        return None, f"{kind}: {exc}"


def packed_blobs(info: ElfInfo, read_cb: ReadCallback) -> Tuple[Tuple[PackedBlob, ...], Tuple[str, ...]]:
    """The relocation tables of the file and notes about the ones that could not be read.

    A file range that several tags name is read once (the blobs share its bytes).
    """
    word = info.ptrsize
    blobs: List[PackedBlob] = []
    notes: List[str] = []
    reads: Dict[Tuple[int, int], bytes] = {}

    def read_once(offset: int, size: int) -> bytes:
        if (offset, size) not in reads:
            reads[(offset, size)] = read_cb(offset, size)
        return reads[(offset, size)]

    for kind, addr_tag, size_tag, ent in (
            ("APS2 REL", "ANDROID_REL", "ANDROID_RELSZ", 0),
            ("APS2 RELA", "ANDROID_RELA", "ANDROID_RELASZ", 0),
            ("RELR", "RELR", "RELRSZ", word),
            ("Android RELR", "ANDROID_RELR", "ANDROID_RELRSZ", word),
            ("RELA", "RELA", "RELASZ", 3 * word),
            ("REL", "REL", "RELSZ", 2 * word)):
        blob, note = _blob(info, read_once, kind, addr_tag, size_tag, ent)
        if blob is not None:
            blobs.append(blob)
        if note:
            notes.append(note)
    for kind, tag in (("RELR", "RELRENT"), ("Android RELR", "ANDROID_RELRENT")):
        value = info.dynamic.get(DT[tag])
        if value is not None and value != word:
            notes.append(f"{kind}: entry size {value} is not the pointer size {word}")
            blobs = [b for b in blobs if b.kind != kind]
    return tuple(blobs), tuple(notes)


#: ``nchain`` argument of :func:`dynsym_value` meaning "read it from the file".
_READ_NCHAIN = -1


def dynsym_count(info: ElfInfo, read_cb: ReadCallback) -> Optional[int]:
    """``DT_HASH``'s chain count (the number of dynamic symbols): ``None`` without a mapped hash table, 0 when
    the table cannot be read (then no symbol is trusted)."""
    hash_addr = info.dynamic.get(DT["HASH"])
    if hash_addr is None:
        return None
    offset = vaddr_to_offset(info, hash_addr, 8)
    if offset is None:
        return None
    try:
        head = ByteReader(read_exact(read_cb, offset, 8, info.file_size), big_endian=info.big_endian)
        head.u32()
        return head.u32()
    except ParseError:
        return 0


def dynsym_value(info: ElfInfo, read_cb: ReadCallback, index: int, nchain: Optional[int] = _READ_NCHAIN
                 ) -> Optional[int]:
    """The value of the defined dynamic symbol ``index`` (``None`` when undefined or unreadable).

    The symbol table has no size of its own: the index is bounded by
    ``DT_HASH``'s chain count when present (pass ``nchain`` from
    :func:`dynsym_count` to read it once for many symbols), else by
    ``DT_STRTAB`` when it follows the table, and always by the file-backed
    part of the segment.
    """
    symtab = info.dynamic.get(DT["SYMTAB"])
    if symtab is None or index <= 0:
        return None
    entsize = info.dynamic.get(DT["SYMENT"], 24 if info.is64 else 16)
    if entsize != (24 if info.is64 else 16):
        return None
    if nchain == _READ_NCHAIN:
        nchain = dynsym_count(info, read_cb)
    if nchain is not None and index >= nchain:
        return None
    strtab = info.dynamic.get(DT["STRTAB"])
    if strtab is not None and strtab > symtab and symtab + (index + 1) * entsize > strtab:
        return None
    offset = vaddr_to_offset(info, symtab + index * entsize, entsize)
    if offset is None:
        return None
    try:
        entry = ByteReader(read_exact(read_cb, offset, entsize, info.file_size), big_endian=info.big_endian)
    except ParseError:
        return None
    if info.is64:
        entry.u32()  # st_name
        entry.u8()  # st_info
        entry.u8()  # st_other
        shndx = entry.u16()
        value = entry.u64()
    else:
        entry.u32()  # st_name
        value = entry.u32()
        entry.u32()  # st_size
        entry.u8()
        entry.u8()
        shndx = entry.u16()
    return value if shndx != 0 else None


def image_limit(file_size: int) -> int:
    """Most bytes an image of a file of ``file_size`` bytes maps: four times the file plus 1 MiB, at most
    :data:`MAX_IMAGE` (segments that map the same bytes again and again cannot make it larger)."""
    return min(MAX_IMAGE, 4 * max(0, file_size) + (1 << 20))


def map_image(info: ElfInfo, read_cb: ReadCallback, delta: int = 0, max_bytes: Optional[int] = None
              ) -> MemoryImage:
    """The file-backed part of every ``PT_LOAD`` at its address plus ``delta``, as a loader maps it.

    This is what a view of the file holds before relocation; the scripts and
    tests that work without Binary Ninja use it in place of a view.  At most
    ``max_bytes`` are mapped (default :func:`image_limit`); segments that map
    the same file range share one copy of its bytes.
    """
    limit = image_limit(info.file_size) if max_bytes is None else max_bytes
    regions = []
    total = 0
    read: Dict[Tuple[int, int], bytes] = {}
    for segment in info.loads:
        if segment.filesz <= 0:
            continue
        total += segment.filesz
        if total > limit:
            raise LimitError(f"more than {limit} bytes of segments", segment.offset)
        key = (segment.offset, segment.filesz)
        if key not in read:
            read[key] = read_exact(read_cb, segment.offset, segment.filesz, info.file_size)
        data = read[key]
        regions.append(Region(segment.vaddr + delta, data, "", True, bool(segment.flags & 2),
                              bool(segment.flags & 1)))
    return MemoryImage(regions, ptrsize=info.ptrsize, big_endian=info.big_endian, thumb=info.machine == 40)
