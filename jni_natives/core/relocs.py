"""Decoders for the packed relocation formats and the overlay builder.

* APS2 (Android packed relocations, ``DT_ANDROID_REL``/``DT_ANDROID_RELA``):
  the magic ``APS2``, then SLEB128 values: the relocation count and the
  initial offset, followed by groups.  A group starts with its size and
  flags; flag 1 (grouped by info) gives one ``r_info`` for the group, flag 2
  (grouped by offset delta) one offset increment, flag 4 (grouped by
  addend) one addend increment, and flag 8 (has addend) says addends are
  present at all (a REL table may not have them).  Fields that are not
  grouped follow per relocation.  Offsets and addends are delta-coded; a
  group without addends resets the addend to 0.
* RELR (``DT_RELR`` and Android's ``DT_ANDROID_RELR``): words whose low bit
  is 0 are addresses of relative relocations; words whose low bit is 1 are
  bitmaps of the next ``8 * pointer size - 1`` slots.

Both decoders are bounded: the declared count is checked against a limit
before any work, a group cannot claim more relocations than remain, and
RELR expansion is capped.  A group whose every field is grouped reads no
byte per relocation, so the overlay builder takes it as one *stretch*
(first relocation, count, offset step): a stretch that relocates one slot
over and over costs one step, and the part of a stretch outside the image
is counted, not walked.
"""

from __future__ import annotations

import struct
from array import array
from bisect import bisect_left, bisect_right
from types import MappingProxyType
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .elf import ElfInfo, PackedBlob, dynsym_count, dynsym_value, packed_blobs, vaddr_to_offset
from .errors import AnalysisCancelled, LimitError, ParseError
from .memory import MemoryImage, RelocOverlay
from .model import Reloc, RelocSource, RelocSummary
from .reader import ByteReader

__all__ = ["DEFAULT_LIMIT", "MAX_SYMBOLS", "RELOC_KINDS", "build_overlay", "decode_aps2", "decode_rel_table",
           "decode_relr", "overlay_for_elf", "reloc_kinds"]

#: Most relocations one blob may declare.
DEFAULT_LIMIT = 4_000_000
#: Distinct dynamic symbols whose value one overlay reads.
MAX_SYMBOLS = 65536
#: Relocations handled between two cancellation checks.
CANCEL_STEP = 1024
#: Relocations one source may make the overlay builder walk: this many per pointer slot of the image, plus
#: :data:`BUDGET_SLACK`.  Stretches with no step, and the parts of stretches outside the image, are counted
#: without a walk; a loadable library never needs more (each slot is relocated once), and a source that does is
#: read up to the budget.
BUDGET_FACTOR = 4
BUDGET_SLACK = 65536

GROUPED_BY_INFO = 1
GROUPED_BY_OFFSET_DELTA = 2
GROUPED_BY_ADDEND = 4
GROUP_HAS_ADDEND = 8
_KNOWN_FLAGS = GROUPED_BY_INFO | GROUPED_BY_OFFSET_DELTA | GROUPED_BY_ADDEND | GROUP_HAS_ADDEND
_U64 = (1 << 64) - 1

#: ``machine -> (relative types, absolute pointer types for 32-bit, for 64-bit)``.
RELOC_KINDS = MappingProxyType({
    183: (frozenset({1027}), frozenset({257}), frozenset({257})),  # R_AARCH64_RELATIVE, R_AARCH64_ABS64
    62: (frozenset({8}), frozenset({1}), frozenset({1})),  # R_X86_64_RELATIVE, R_X86_64_64
    40: (frozenset({23}), frozenset({2}), frozenset({2})),  # R_ARM_RELATIVE, R_ARM_ABS32
    3: (frozenset({8}), frozenset({1}), frozenset({1})),  # R_386_RELATIVE, R_386_32
    243: (frozenset({3}), frozenset({1}), frozenset({2})),  # R_RISCV_RELATIVE, R_RISCV_32 / R_RISCV_64
})

#: ``(first relocation, how many, offset step)``: relocation ``i`` is the first one at ``offset + i * step``.
Stretch = Tuple[Reloc, int, int]


def reloc_kinds(machine: int, is64: bool = True) -> Tuple[frozenset, frozenset]:
    """``(relative types, absolute pointer types)`` of ``machine`` (both empty when unknown)."""
    entry = RELOC_KINDS.get(machine)
    if entry is None:
        return frozenset(), frozenset()
    return entry[0], entry[2] if is64 else entry[1]


def _split(info: int, is64: bool) -> Tuple[int, int]:
    """``(type, symbol)`` of an ``r_info`` value."""
    return (info & 0xFFFFFFFF, info >> 32) if is64 else (info & 0xFF, info >> 8)


def _signed(addend: int) -> int:
    return addend - (1 << 64) if addend >> 63 else addend


def _aps2_stretches(data: bytes, rela: bool, is64: bool, limit: int) -> Iterator[Stretch]:
    """The relocations of an APS2 blob as stretches: a group that reads no byte per relocation (offset delta
    and info grouped, and no per-relocation addend) is one stretch, any other relocation a stretch of one."""
    if limit < 0:
        raise ValueError("limit must not be negative")
    if len(data) < 4 or bytes(data[:4]) != b"APS2":
        raise ParseError("not an APS2 packed relocation table", 0)
    reader = ByteReader(data, 4)
    mask = (1 << (64 if is64 else 32)) - 1
    count = reader.sleb128()
    if count < 0:
        raise ParseError(f"negative relocation count {count}", 4)
    if count > limit:
        raise LimitError(f"{count} relocations (at most {limit})", 4)
    offset = reader.sleb128() & mask
    info = 0
    addend = 0
    done = 0
    while done < count:
        group_at = reader.tell()
        size = reader.sleb128()
        flags = reader.sleb128()
        if size <= 0:
            raise ParseError(f"relocation group of size {size}", group_at)
        if size > count - done:
            raise ParseError(f"group of {size} relocations but only {count - done} remain", group_at)
        if flags < 0 or flags & ~_KNOWN_FLAGS:
            raise ParseError(f"unknown group flags {flags:#x}", group_at)
        by_offset = bool(flags & GROUPED_BY_OFFSET_DELTA)
        by_info = bool(flags & GROUPED_BY_INFO)
        by_addend = bool(flags & GROUPED_BY_ADDEND)
        has_addend = bool(flags & GROUP_HAS_ADDEND)
        if has_addend and not rela:
            raise ParseError("an addend in a REL table", group_at)  # as bionic refuses it
        offset_delta = reader.sleb128() if by_offset else 0
        if by_info:
            info = reader.sleb128() & mask
        if has_addend and by_addend:
            addend = (addend + reader.sleb128()) & _U64
        elif not has_addend:
            addend = 0
        if by_offset and by_info and (by_addend or not has_addend):
            rtype, sym = _split(info, is64)
            first = (offset + offset_delta) & mask
            yield Reloc(first, rtype, sym, _signed(addend) if rela else 0), size, offset_delta & mask
            offset = (offset + size * offset_delta) & mask
        else:
            for _ in range(size):
                offset = (offset + (offset_delta if by_offset else reader.sleb128())) & mask
                if not by_info:
                    info = reader.sleb128() & mask
                if has_addend and not by_addend:
                    addend = (addend + reader.sleb128()) & _U64
                rtype, sym = _split(info, is64)
                yield Reloc(offset, rtype, sym, _signed(addend) if rela else 0), 1, 0
        done += size


def decode_aps2(data: bytes, rela: bool, is64: bool, limit: int = DEFAULT_LIMIT) -> Iterator[Reloc]:
    """The relocations of an APS2 blob, in order."""
    mask = (1 << (64 if is64 else 32)) - 1
    for first, repeat, step in _aps2_stretches(data, rela, is64, limit):
        if repeat == 1:
            yield first
            continue
        for index in range(repeat):
            yield Reloc((first.offset + index * step) & mask, first.rtype, first.sym, first.addend)


def _relr_addresses(data: bytes, ptrsize: int, big_endian: bool, limit: int,
                    should_cancel: Optional[Callable[[], bool]] = None) -> Iterator[int]:
    """The addresses of a RELR table; ``should_cancel`` is polled every :data:`CANCEL_STEP` words, whether or not
    a word relocates anything (a run of empty bitmaps yields nothing for a long time)."""
    if ptrsize not in (4, 8):
        raise ValueError(f"unsupported pointer size {ptrsize!r}")
    if len(data) % ptrsize:
        raise ParseError(f"RELR table of {len(data)} bytes is not a whole number of {ptrsize}-byte words", 0)
    reader = ByteReader(data, big_endian=big_endian)
    top = 1 << (8 * ptrsize)
    bits = 8 * ptrsize - 1
    base: Optional[int] = None
    produced = 0
    for index in range(len(data) // ptrsize):
        if should_cancel is not None and index and not index % CANCEL_STEP and should_cancel():
            raise AnalysisCancelled("cancelled")
        word = reader.word(ptrsize)
        if not word & 1:
            if produced >= limit:
                raise LimitError(f"more than {limit} RELR relocations", index * ptrsize)
            produced += 1
            yield word
            base = word + ptrsize
            continue
        if base is None:
            raise ParseError("a RELR bitmap before the first address", index * ptrsize)
        bitmap = word >> 1
        while bitmap:  # only the set bits are visited
            low = bitmap & -bitmap
            addr = base + (low.bit_length() - 1) * ptrsize
            if addr >= top:
                raise ParseError("a RELR address past the address space", index * ptrsize)
            if produced >= limit:
                raise LimitError(f"more than {limit} RELR relocations", index * ptrsize)
            produced += 1
            yield addr
            bitmap ^= low
        base += bits * ptrsize


def decode_relr(data: bytes, ptrsize: int, big_endian: bool = False, limit: int = DEFAULT_LIMIT,
                should_cancel: Optional[Callable[[], bool]] = None) -> array:
    """The addresses a RELR table relocates, as ``array('Q')`` (``should_cancel`` is polled every
    :data:`CANCEL_STEP` words)."""
    return array("Q", _relr_addresses(data, ptrsize, big_endian, limit, should_cancel))


def decode_rel_table(data: bytes, rela: bool, is64: bool, big_endian: bool = False,
                     limit: int = DEFAULT_LIMIT) -> Iterator[Reloc]:
    """The entries of a plain ``DT_RELA`` or ``DT_REL`` table."""
    size = (24 if rela else 16) if is64 else (12 if rela else 8)
    if len(data) % size:
        raise ParseError(f"relocation table of {len(data)} bytes is not a whole number of {size}-byte entries", 0)
    if len(data) // size > limit:
        raise LimitError(f"{len(data) // size} relocations (at most {limit})", 0)
    order = ">" if big_endian else "<"
    fmt = order + (("QQq" if rela else "QQ") if is64 else ("IIi" if rela else "II"))
    for fields in struct.iter_unpack(fmt, data):
        rtype, sym = _split(fields[1], is64)
        yield Reloc(fields[0], rtype, sym, fields[2] if rela else 0)


def _sample_indexes(count: int, sample: int) -> range:
    if count <= 0 or sample <= 0:
        return range(0)
    step = max(1, count // sample)
    return range(0, count, step)


def _skip_text(skipped: Dict[str, int]) -> str:
    return ", ".join(f"{reason} x{number}" for reason, number in sorted(skipped.items()))


class _Symbols:
    """Dynamic symbol values, read once per symbol and at most :data:`MAX_SYMBOLS` of them."""

    def __init__(self, symbol_cb: Optional[Callable[[int], Optional[int]]]) -> None:
        self.symbol_cb = symbol_cb
        self.values: Dict[int, Optional[int]] = {}
        self.refused = 0

    def get(self, index: int) -> Optional[int]:
        if self.symbol_cb is None:
            return None
        if index not in self.values:
            if len(self.values) >= MAX_SYMBOLS:
                self.refused += 1
                return None
            self.values[index] = self.symbol_cb(index)
        return self.values[index]


class _SlotBits:
    """One bit per pointer slot of the image: which slots a source relocated already."""

    def __init__(self, image: MemoryImage) -> None:
        self.regions = image.regions
        self.starts = [region.start for region in self.regions]
        self.ptrsize = image.ptrsize
        self.bits: Dict[int, bytearray] = {}

    def add(self, addr: int) -> bool:
        """Mark the (mapped) slot at ``addr``; False when it was marked before."""
        index = bisect_right(self.starts, addr) - 1
        region = self.regions[index]
        slot = (addr - region.start) // self.ptrsize
        bits = self.bits.get(index)
        if bits is None:
            bits = self.bits[index] = bytearray(len(region.data) // self.ptrsize // 8 + 1)
        byte, bit = divmod(slot, 8)
        if bits[byte] >> bit & 1:
            return False
        bits[byte] |= 1 << bit
        return True


class _Spans:
    """The first (``los``) and last (``his``) pointer slot address of every region of an image, both increasing
    (the regions of a :class:`MemoryImage` are sorted and do not overlap)."""

    def __init__(self, image: MemoryImage) -> None:
        ptrsize = image.ptrsize
        spans = [(region.start, region.end - ptrsize) for region in image.regions if len(region.data) >= ptrsize]
        self.los = [lo for lo, _hi in spans]
        self.his = [hi for _lo, hi in spans]

    def holds(self, addr: int) -> bool:
        """``addr`` is the address of a pointer slot inside a region (one binary search)."""
        index = bisect_right(self.los, addr) - 1
        return index >= 0 and addr <= self.his[index]


def _visits(view0: int, step: int, repeat: int, mask: int, spans: _Spans) -> Tuple[List[range], int]:
    """The indexes of a stretch whose address may be a mapped slot (the others are outside the image), and the
    number of spans or indexes looked at.

    ``view0`` is the view address of relocation 0 and ``step`` the signed
    offset step.  A stretch that wraps around the address space is visited
    whole.  Only the regions between the first and the last address of the
    stretch are looked at (two binary searches), and when the stretch has
    fewer relocations than there are such regions, each of its addresses is
    looked up instead: a stretch costs ``O(log R + min(repeat, R))``, so a
    source costs at most its relocation count times ``log R``.
    """
    last = view0 + (repeat - 1) * step
    if not 0 <= last <= mask:
        return [range(repeat)], 1
    low, high = (view0, last) if step > 0 else (last, view0)
    first = bisect_left(spans.his, low)  # the first region whose last slot is not below the stretch
    end = bisect_right(spans.los, high)  # the regions before ``end`` start at or below its top
    if end <= first:
        return [], 1
    if end - first > repeat:
        return [range(index, index + 1) for index in range(repeat) if spans.holds(view0 + index * step)], repeat
    out = []
    for position in range(first, end):
        lo, hi = spans.los[position], spans.his[position]
        if step > 0:
            first_index = max(0, -((view0 - lo) // step))
            last_index = min(repeat - 1, (hi - view0) // step)
        else:
            back = -step
            first_index = max(0, -((hi - view0) // back))
            last_index = min(repeat - 1, (view0 - lo) // back)
        if first_index <= last_index:
            out.append(range(first_index, last_index + 1))
    return out, end - first


def build_overlay(info: ElfInfo, blobs: Sequence[PackedBlob], view_ptr_cb: Callable[[int], Optional[int]],
                  file_ptr_cb: Callable[[int], Optional[int]], image: MemoryImage, delta: int, *, sample: int = 64,
                  limit: int = DEFAULT_LIMIT, symbol_cb: Optional[Callable[[int], Optional[int]]] = None,
                  should_cancel: Optional[Callable[[], bool]] = None, plain: bool = False
                  ) -> Tuple[RelocOverlay, RelocSummary]:
    """Decode the packed relocation ``blobs`` into an overlay for ``image`` (the view, rebased by ``delta``).

    ``view_ptr_cb(address)`` reads what the view holds at a view address and
    ``file_ptr_cb(vaddr)`` what the file holds at a link-time address (both
    ``None`` when unreadable); ``symbol_cb(index)`` gives a defined dynamic
    symbol's value (read once per symbol).  Up to ``sample`` slots per source
    are compared with the expected values: a source the view already applied
    (LIEF's relocation analyzer, a future loader) contributes nothing, and
    implicit-addend slots contribute only when the view is rebased (at the
    link base they already hold the right value).  Plain ``RELA``/``REL``
    tables are listed and left to the view's loader, unless ``plain`` (an
    image mapped without a loader, as :func:`.elf.map_image` makes it).  A
    source relocates each slot once (later relocations of the same slot are
    counted as repeated), so it supplies at most one value per pointer slot
    of the image; a table that two tags name is decoded once.
    """
    ptrsize = info.ptrsize
    mask = (1 << (8 * ptrsize)) - 1
    relative, absolute = reloc_kinds(info.machine, info.is64)
    exp_addrs_all = array("Q")
    exp_values_all = array("Q")
    implicit = array("Q")
    sources: List[RelocSource] = []
    notes: List[str] = []
    symbols = _Symbols(symbol_cb)
    decoded: Dict[Tuple[int, int], str] = {}
    if not relative:
        notes.append(f"no relocation support for {info.machine_name}; the view's values are used")
    for blob in blobs:
        kind = blob.kind
        if kind in ("RELA", "REL") and not plain:
            count = len(blob.data) // blob.entsize if blob.entsize else 0
            sources.append(RelocSource(kind, count, False, 0, 0, "left to the view's loader"))
            continue
        if not relative:
            sources.append(RelocSource(kind, 0, False, 0, 0, "not decoded (unknown machine)"))
            continue
        same = decoded.get((blob.vaddr, len(blob.data)))
        if same is not None:
            sources.append(RelocSource(kind, 0, False, 0, 0, f"the same table as {same}; not decoded again"))
            continue
        decoded[(blob.vaddr, len(blob.data))] = kind
        result = _decode_source(blob, info, relative, absolute, image, delta, limit, file_ptr_cb, symbols,
                                should_cancel)
        if isinstance(result, str):
            sources.append(RelocSource(kind, 0, False, 0, 0, f"not decoded: {result}"))
            notes.append(f"{kind}: {result}; the view's values are used")
            continue
        count, skipped, exp_addrs, exp_values, imp_addrs, imp_links, stopped, error = result
        if error is not None:
            notes.append(f"{kind}: {error}; only the first {count} relocations were decoded")
        skipped_total = sum(skipped.values())
        detail = (f"; skipped {_skip_text(skipped)}" if skipped else "") + stopped
        if not exp_addrs and not imp_addrs:
            sources.append(RelocSource(kind, count, False, 0, skipped_total, f"no usable slots{detail}"))
            continue
        sampled = matches = 0
        for index in _sample_indexes(len(exp_addrs), sample):
            current = view_ptr_cb(exp_addrs[index])
            if current is not None:
                sampled += 1
                matches += current == exp_values[index]
        if delta:
            for index in _sample_indexes(len(imp_addrs), sample):
                current = view_ptr_cb(imp_addrs[index])
                in_file = file_ptr_cb(imp_links[index])
                if current is not None and in_file is not None:
                    sampled += 1
                    matches += current == (in_file + delta) & mask
        if sampled and matches * 2 > sampled:
            sources.append(RelocSource(kind, count, True, 0, skipped_total, f"already applied by the view{detail}"))
            continue
        exp_addrs_all.extend(exp_addrs)
        exp_values_all.extend(exp_values)
        overlaid = len(exp_addrs)
        if delta:
            implicit.extend(imp_addrs)
            overlaid += len(imp_addrs)
        if not overlaid:
            sources.append(RelocSource(kind, count, False, 0, skipped_total, f"in place at the link base{detail}"))
            continue
        how = "not sampled" if not sampled else f"{sampled - matches} of {sampled} sampled slots differ"
        sources.append(RelocSource(kind, count, False, overlaid, skipped_total, f"overlay used ({how}){detail}"))
    if symbols.refused:
        notes.append(f"relocations name more than {MAX_SYMBOLS} dynamic symbols; {symbols.refused} relocations "
                     "against the others were skipped")
    overlay = RelocOverlay.from_arrays(exp_addrs_all, exp_values_all, implicit, delta=delta, ptrsize=ptrsize,
                                       should_cancel=should_cancel)
    return overlay, RelocSummary(tuple(sources), delta, tuple(notes))


def _stretches(blob: PackedBlob, info: ElfInfo, rel_type: int, is_rela: bool, limit: int,
               should_cancel: Optional[Callable[[], bool]] = None) -> Iterator[Stretch]:
    if blob.kind.startswith("APS2"):
        return _aps2_stretches(blob.data, is_rela, info.is64, limit)
    if blob.kind in ("RELA", "REL"):
        return ((reloc, 1, 0) for reloc in decode_rel_table(blob.data, is_rela, info.is64, info.big_endian, limit))
    return ((Reloc(addr, rel_type, 0, 0), 1, 0)
            for addr in _relr_addresses(blob.data, info.ptrsize, info.big_endian, limit, should_cancel))


def _decode_source(blob: PackedBlob, info: ElfInfo, relative: frozenset, absolute: frozenset, image: MemoryImage,
                   delta: int, limit: int, file_ptr_cb: Callable[[int], Optional[int]], symbols: _Symbols,
                   should_cancel: Optional[Callable[[], bool]]):
    """``(count, skipped, explicit addresses, their values, implicit addresses, their link addresses, a note
    when the walk stopped, the error that stopped it or None)``, or the error text when the blob cannot be
    decoded at all.  Bad data after the first relocation keeps the relocations decoded before it."""
    ptrsize = info.ptrsize
    mask = (1 << (8 * ptrsize)) - 1
    half = (mask + 1) >> 1
    is_rela = blob.kind in ("APS2 RELA", "RELA")
    skipped: Dict[str, int] = {}
    exp_addrs = array("Q")
    exp_values = array("Q")
    imp_addrs = array("Q")
    imp_links = array("Q")
    slots = _SlotBits(image)
    spans = _Spans(image)

    def take(addr: int, link: int, reloc: Reloc) -> Optional[str]:
        """Add the relocation of the slot at view address ``addr`` (link address ``link``), or say why not."""
        if not image.is_mapped(addr, ptrsize):
            return "outside the image"
        if addr % ptrsize:
            return "misaligned"
        if reloc.rtype in relative:
            if not slots.add(addr):
                return "repeated slot"
            if is_rela:
                exp_addrs.append(addr)
                exp_values.append((reloc.addend + delta) & mask)
            else:
                imp_addrs.append(addr)
                imp_links.append(link)
            return None
        if reloc.rtype in absolute and reloc.sym:
            symbol = symbols.get(reloc.sym)
            in_place = 0 if is_rela else file_ptr_cb(link)
            if symbol is None:
                return "undefined symbol"
            if in_place is None:
                return "unreadable addend"
            if not slots.add(addr):
                return "repeated slot"
            exp_addrs.append(addr)
            exp_values.append((symbol + reloc.addend + in_place + delta) & mask)
            return None
        return f"type {reloc.rtype}"

    def skip(reason: Optional[str], number: int = 1) -> None:
        if reason is not None and number > 0:
            skipped[reason] = skipped.get(reason, 0) + number

    count = 0
    steps = 0  # relocations walked one at a time (what the budget limits)
    looked = 0  # stretch work since the last cancellation check (stretches, and the regions or indexes they looked at)
    budget = BUDGET_FACTOR * image.slot_count + BUDGET_SLACK
    stopped = False
    try:
        for first, repeat, step in _stretches(blob, info, min(relative), is_rela, limit, should_cancel):
            view0 = (first.offset + delta) & mask
            if repeat == 1 or not step:
                steps += 1
                if should_cancel is not None and not steps % CANCEL_STEP and should_cancel():
                    raise AnalysisCancelled("cancelled")
                if steps > budget:
                    stopped = True
                    break
                count += repeat
                reason = take(view0, first.offset, first)
                skip(reason)
                skip(reason or "repeated slot", repeat - 1)  # a stretch with no step relocates one slot
                continue
            # a stretch that misses the image walks nothing, so it is counted here (and polled) on its own
            looked += 1
            if looked >= CANCEL_STEP:
                looked = 0
                if should_cancel is not None and should_cancel():
                    raise AnalysisCancelled("cancelled")
            count += repeat
            signed = step - (mask + 1) if step >= half else step
            visits, cost = _visits(view0, signed, repeat, mask, spans)
            looked += cost
            skip("outside the image", repeat - sum(len(indexes) for indexes in visits))
            for indexes in visits:
                for index in indexes:
                    steps += 1
                    if should_cancel is not None and not steps % CANCEL_STEP and should_cancel():
                        raise AnalysisCancelled("cancelled")
                    if steps > budget:
                        stopped = True
                        break
                    skip(take((view0 + index * signed) & mask, (first.offset + index * signed) & mask, first))
                if stopped:
                    break
            if stopped:
                break
    except ParseError as exc:
        if not count:
            return str(exc)
        # keep what was decoded before the bad data (the sampling still decides whether it is used)
        error = str(exc)
        return (count, skipped, exp_addrs, exp_values, imp_addrs, imp_links,
                f"; decoding stopped after {count} relocations: {error}", error)
    note = f"; read up to {budget} relocations ({BUDGET_FACTOR} per pointer slot of the image)" if stopped else ""
    return count, skipped, exp_addrs, exp_values, imp_addrs, imp_links, note, None


def overlay_for_elf(info: ElfInfo, read_cb: Callable[[int, int], bytes], image: MemoryImage, delta: int, *,
                    sample: int = 64, limit: int = DEFAULT_LIMIT, should_cancel: Optional[Callable[[], bool]] = None,
                    plain: bool = False) -> Tuple[RelocOverlay, RelocSummary]:
    """:func:`build_overlay` for ``image`` (a view of the file ``read_cb`` reads, rebased by ``delta``).

    The view's values are read from ``image`` itself (without an overlay);
    the file's from ``read_cb``; symbol values from the dynamic symbol table
    (its size read once).  Plain ``RELA``/``REL`` tables are decoded only
    when ``plain`` is True (an image without a loader).
    """
    blobs, blob_notes = packed_blobs(info, read_cb)
    ptrsize = info.ptrsize
    order = "big" if info.big_endian else "little"
    bare = image.with_overlay(None)
    nchain = dynsym_count(info, read_cb)

    def view_ptr(addr: int) -> Optional[int]:
        try:
            return bare.raw_ptr(addr)
        except ParseError:
            return None

    def file_ptr(vaddr: int) -> Optional[int]:
        offset = vaddr_to_offset(info, vaddr, ptrsize)
        if offset is None:
            return None
        try:
            data = read_cb(offset, ptrsize)
        except Exception:  # an unreadable file is the same as a missing value
            return None
        return int.from_bytes(bytes(data), order) if len(data) == ptrsize else None

    def symbol(index: int) -> Optional[int]:
        return dynsym_value(info, read_cb, index, nchain)

    overlay, summary = build_overlay(info, blobs, view_ptr, file_ptr, bare, delta, sample=sample, limit=limit,
                                     symbol_cb=symbol, should_cancel=should_cancel, plain=plain)
    notes = tuple(info.notes) + tuple(blob_notes)
    if notes:
        summary = RelocSummary(summary.sources, summary.delta, notes + summary.notes)
    return overlay, summary
