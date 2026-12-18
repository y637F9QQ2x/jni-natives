"""A bounds-checked, read-only model of the mapped memory of a binary.

The analysis never sees a file format: the adapter (or a test) describes the
binary as address ranges with their bytes and permissions, plus the pointer
size and byte order.  Every read is checked and a read outside the mapped
ranges raises :class:`ParseError`, never ``IndexError`` or ``struct.error``.

A :class:`RelocOverlay` supplies pointer values that exist only in
relocations (Android packed relocations with explicit addends, or slots
that must be rebased).  :meth:`MemoryImage.ptr` and
:meth:`MemoryImage.windows` apply it; :meth:`MemoryImage.raw_ptr` reads
the bytes as they are.
"""

from __future__ import annotations

import bisect
import heapq
import struct
from array import array
from itertools import islice
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

from .errors import AnalysisCancelled, LimitError, ParseError
from .model import Region

__all__ = ["MAX_CSTRING", "MemoryImage", "Region", "RelocOverlay", "SORT_CHUNK", "WINDOW_OVERLAP"]

#: Longest C string :meth:`MemoryImage.cstring` reads by default.
MAX_CSTRING = 4096
#: Pointer slots consecutive windows share (a JNINativeMethod entry is three slots long).
WINDOW_OVERLAP = 2
#: Overlay entries one ``sorted()`` call sorts at most (one C-level call holds the GIL for its whole run).
SORT_CHUNK = 262144
#: Overlay entries merged (or filtered) between two cancellation checks.
CANCEL_STEP = 1024

Cancel = Optional[Callable[[], bool]]


def _check(should_cancel: Cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise AnalysisCancelled("cancelled")


def _increasing(values: Sequence[int]) -> bool:
    """``values`` is strictly increasing (sorted, no repeats)."""
    return all(low < high for low, high in zip(values, islice(values, 1, None)))


def _batches(items: Iterator[int], should_cancel: Cancel) -> Iterator[List[int]]:
    """``items`` in lists of :data:`CANCEL_STEP`, with a cancellation check before each."""
    while True:
        _check(should_cancel)
        batch = list(islice(items, CANCEL_STEP))
        if not batch:
            return
        yield batch


def _sorted_pairs(addrs: array, values: array, should_cancel: Cancel = None) -> Tuple[array, array]:
    """``addrs`` sorted without repeats and their ``values``; of repeated addresses the last value wins.

    The indexes are sorted in chunks of :data:`SORT_CHUNK` and the chunks
    merged in Python, so no single call holds the GIL over the whole
    overlay.  Both steps are stable (a chunk's ``sorted`` keeps equal
    addresses in order, and the merge takes equal addresses from earlier
    chunks first), so later pairs stay later and the last value wins.
    """
    if _increasing(addrs):
        return addrs, values
    key = addrs.__getitem__
    chunks = []
    for low in range(0, len(addrs), SORT_CHUNK):
        _check(should_cancel)
        chunks.append(sorted(range(low, min(len(addrs), low + SORT_CHUNK)), key=key))
    merged = heapq.merge(*chunks, key=key) if len(chunks) > 1 else iter(chunks[0])
    out_addrs = array("Q")
    out_values = array("Q")
    for batch in _batches(merged, should_cancel):
        for index in batch:
            addr = addrs[index]
            if out_addrs and out_addrs[-1] == addr:
                out_values[-1] = values[index]
            else:
                out_addrs.append(addr)
                out_values.append(values[index])
    return out_addrs, out_values


def _sorted_unique(addrs: array, should_cancel: Cancel = None) -> array:
    """``addrs`` sorted without repeats (sorted in chunks and merged, like :func:`_sorted_pairs`)."""
    if _increasing(addrs):
        return addrs
    chunks = []
    for low in range(0, len(addrs), SORT_CHUNK):
        _check(should_cancel)
        chunks.append(sorted(addrs[low:low + SORT_CHUNK]))
    merged = heapq.merge(*chunks) if len(chunks) > 1 else iter(chunks[0])
    out = array("Q")
    for batch in _batches(merged, should_cancel):
        for addr in batch:
            if not out or out[-1] != addr:
                out.append(addr)
    return out


def _without(addrs: array, remove: array, should_cancel: Cancel = None) -> array:
    """The sorted ``addrs`` that are not in the sorted ``remove`` (one merge pass)."""
    if not remove:
        return addrs
    out = array("Q")
    other = 0
    for batch in _batches(iter(addrs), should_cancel):
        for addr in batch:
            while other < len(remove) and remove[other] < addr:
                other += 1
            if other >= len(remove) or remove[other] != addr:
                out.append(addr)
    return out


class RelocOverlay:
    """Pointer values from relocations, keyed by view address.

    ``explicit`` maps an address to its value (relocations with an explicit
    addend); ``implicit`` addresses hold their raw value plus ``delta``
    (relative relocations with the addend in place).  Both are kept as
    sorted ``array('Q')`` (16 bytes per explicit slot), not as dicts;
    :meth:`from_arrays` builds an overlay from such arrays without any
    per-slot Python object.
    """

    __slots__ = ("_exp_addr", "_exp_value", "_imp_addr", "delta", "mask")

    def __init__(self, explicit: Iterable[Tuple[int, int]] = (), implicit: Iterable[int] = (), *,
                 delta: int = 0, ptrsize: int = 8) -> None:
        if ptrsize not in (4, 8):
            raise ValueError(f"unsupported pointer size {ptrsize!r}")
        mask = (1 << (8 * ptrsize)) - 1
        addrs = array("Q")
        values = array("Q")
        for addr, value in explicit:
            if 0 <= addr < 1 << 64:
                addrs.append(addr)
                values.append(value & mask)
        self._fill(addrs, values, array("Q", (a for a in implicit if 0 <= a < 1 << 64)), delta, ptrsize)

    @classmethod
    def from_arrays(cls, exp_addrs: array, exp_values: array, imp_addrs: Optional[array] = None, *,
                    delta: int = 0, ptrsize: int = 8, should_cancel: Cancel = None) -> "RelocOverlay":
        """An overlay from parallel ``array('Q')`` of explicit addresses and values and an array of implicit
        addresses (in any order; of repeated explicit addresses the last value wins).

        ``should_cancel`` is polled between the sorted chunks and every
        :data:`CANCEL_STEP` entries of the merges (:class:`.errors.AnalysisCancelled`).
        """
        if ptrsize not in (4, 8):
            raise ValueError(f"unsupported pointer size {ptrsize!r}")
        if len(exp_addrs) != len(exp_values):
            raise ValueError("explicit addresses and values differ in length")
        overlay = object.__new__(cls)
        mask = (1 << (8 * ptrsize)) - 1
        if ptrsize == 8:
            values = exp_values
        else:
            values = array("Q")
            for low in range(0, len(exp_values), SORT_CHUNK):
                _check(should_cancel)
                values.extend(value & mask for value in exp_values[low:low + SORT_CHUNK])
        overlay._fill(exp_addrs, values, imp_addrs if imp_addrs is not None else array("Q"), delta, ptrsize,
                      should_cancel)
        return overlay

    def _fill(self, exp_addrs: array, exp_values: array, imp_addrs: array, delta: int, ptrsize: int,
              should_cancel: Cancel = None) -> None:
        self.mask = (1 << (8 * ptrsize)) - 1
        self._exp_addr, self._exp_value = _sorted_pairs(exp_addrs, exp_values, should_cancel)
        self._imp_addr = _without(_sorted_unique(imp_addrs, should_cancel), self._exp_addr, should_cancel)
        self.delta = delta

    def __len__(self) -> int:
        return len(self._exp_addr) + len(self._imp_addr)

    def __bool__(self) -> bool:
        return len(self) > 0

    def lookup(self, addr: int, raw: int) -> int:
        """The value of the slot at ``addr`` whose bytes read ``raw``."""
        index = bisect.bisect_left(self._exp_addr, addr)
        if index < len(self._exp_addr) and self._exp_addr[index] == addr:
            return self._exp_value[index]
        index = bisect.bisect_left(self._imp_addr, addr)
        if index < len(self._imp_addr) and self._imp_addr[index] == addr:
            return (raw + self.delta) & self.mask
        return raw

    def covers(self, addr: int) -> bool:
        for table in (self._exp_addr, self._imp_addr):
            index = bisect.bisect_left(table, addr)
            if index < len(table) and table[index] == addr:
                return True
        return False

    def patch(self, start: int, values: List[int], size: int) -> None:
        """Apply the overlay to ``values``, the pointer slots from ``start`` (``size`` bytes apart)."""
        end = start + len(values) * size
        lo = bisect.bisect_left(self._exp_addr, start)
        hi = bisect.bisect_left(self._exp_addr, end)
        for index in range(lo, hi):
            addr = self._exp_addr[index]
            offset = addr - start
            if not offset % size:
                values[offset // size] = self._exp_value[index]
        lo = bisect.bisect_left(self._imp_addr, start)
        hi = bisect.bisect_left(self._imp_addr, end)
        for index in range(lo, hi):
            offset = self._imp_addr[index] - start
            if not offset % size:
                slot = offset // size
                values[slot] = (values[slot] + self.delta) & self.mask


class MemoryImage:
    """Non-overlapping regions sorted by address, read with one pointer size and byte order.

    Overlaps are resolved in address order: a region inside an earlier one is
    dropped, and the overlapping start of a region that extends past an
    earlier one is cut off.  Both are listed in :attr:`dropped`; empty
    regions are ignored.  ``thumb`` marks an ARM image whose function
    pointers may carry the Thumb bit.
    """

    def __init__(self, regions: Iterable[Region], *, ptrsize: int = 8, big_endian: bool = False,
                 overlay: Optional[RelocOverlay] = None, thumb: bool = False) -> None:
        if ptrsize not in (4, 8):
            raise ParseError(f"unsupported pointer size {ptrsize}")
        kept: List[Region] = []
        dropped: List[Region] = []
        for region in sorted((r for r in regions if r.data), key=lambda r: (r.start, -len(r.data))):
            if region.start < 0:
                dropped.append(region)
            elif kept and region.start < kept[-1].end:
                dropped.append(region)
                if region.end > kept[-1].end:
                    cut = kept[-1].end - region.start
                    kept.append(Region(kept[-1].end, region.data[cut:], region.name, region.readable,
                                       region.writable, region.executable))
            else:
                kept.append(region)
        self._regions: Tuple[Region, ...] = tuple(kept)
        self._starts = [r.start for r in kept]
        self.dropped: Tuple[Region, ...] = tuple(dropped)
        self.ptrsize = ptrsize
        self.big_endian = big_endian
        self.thumb = thumb
        self.overlay = overlay if overlay else None
        order = ">" if big_endian else "<"
        self.order = order
        self._ptr = struct.Struct(order + ("Q" if ptrsize == 8 else "I"))
        self._exec = tuple((r.start, r.end) for r in kept if r.executable)
        self._exec_starts = [lo for lo, _hi in self._exec]

    def with_overlay(self, overlay: Optional[RelocOverlay]) -> "MemoryImage":
        """The same memory with ``overlay`` (``None``: without one); the region bytes are shared."""
        clone = object.__new__(MemoryImage)
        clone.__dict__.update(self.__dict__)
        clone.overlay = overlay if overlay else None
        return clone

    # ------------------------------------------------------------------ geometry

    @property
    def regions(self) -> Tuple[Region, ...]:
        return self._regions

    @property
    def start(self) -> int:
        return self._regions[0].start if self._regions else 0

    @property
    def end(self) -> int:
        return self._regions[-1].end if self._regions else 0

    def region_at(self, addr: int) -> Optional[Region]:
        """The region that maps ``addr`` (``None`` when it is unmapped)."""
        if not isinstance(addr, int):
            return None
        index = bisect.bisect_right(self._starts, addr) - 1
        if index >= 0 and addr < self._regions[index].end:
            return self._regions[index]
        return None

    def is_mapped(self, addr: int, size: int = 1) -> bool:
        """``[addr, addr + size)`` lies inside one region."""
        region = self.region_at(addr)
        return region is not None and size >= 0 and addr + size <= region.end

    def is_executable(self, addr: int) -> bool:
        if not isinstance(addr, int):
            return False
        index = bisect.bisect_right(self._exec_starts, addr) - 1
        return index >= 0 and addr < self._exec[index][1]

    def code_address(self, value: int) -> Optional[Tuple[int, bool]]:
        """``(address, thumb)`` when ``value`` points at executable memory.

        Bit 0 selects Thumb code only on an ARM image; elsewhere an odd
        address is an ordinary code address (x86 functions need no
        alignment: ``-Os`` code, MSVC incremental-link thunks).
        """
        if value & 1 and self.thumb:
            if self.is_executable(value - 1):
                return value - 1, True
            return None
        if self.is_executable(value):
            return value, False
        return None

    # ------------------------------------------------------------------ reads

    def read(self, addr: int, size: int) -> bytes:
        """``size`` bytes at ``addr``; the range must lie inside one region."""
        if not isinstance(size, int) or size < 0:
            raise ParseError(f"invalid read size {size!r}", addr if isinstance(addr, int) else None)
        region = self.region_at(addr)
        if region is None or addr + size > region.end:
            raise ParseError(f"read of {size} bytes outside the mapped memory", addr if isinstance(addr, int) else None)
        offset = addr - region.start
        return region.data[offset:offset + size]

    def byte_at(self, addr: int) -> Optional[int]:
        """The byte at ``addr`` (``None`` when it is unmapped); a cheap check before a string is decoded."""
        region = self.region_at(addr)
        return region.data[addr - region.start] if region is not None else None

    @property
    def slot_count(self) -> int:
        """How many pointer-sized slots the mapped memory holds."""
        return sum(len(region.data) for region in self._regions) // self.ptrsize

    def raw_ptr(self, addr: int) -> int:
        """The pointer-sized value the bytes at ``addr`` hold (no overlay)."""
        return self._ptr.unpack(self.read(addr, self.ptrsize))[0]

    def ptr(self, addr: int) -> int:
        """The pointer at ``addr``, with the relocation overlay applied."""
        raw = self.raw_ptr(addr)
        return self.overlay.lookup(addr, raw) if self.overlay is not None else raw

    def ptrs(self, addr: int, count: int) -> Tuple[int, ...]:
        if not isinstance(count, int) or count < 0:
            raise ParseError(f"invalid count {count!r}", addr if isinstance(addr, int) else None)
        data = self.read(addr, self.ptrsize * count)
        values = [value for (value,) in self._ptr.iter_unpack(data)]
        if self.overlay is not None:
            self.overlay.patch(addr, values, self.ptrsize)
        return tuple(values)

    def cstring(self, addr: int, limit: int = MAX_CSTRING) -> bytes:
        """The NUL-terminated bytes at ``addr`` (without the NUL), at most ``limit`` long.

        The terminator is searched in place, so the work and the copy are
        proportional to the string, not to ``limit``.
        """
        region = self.region_at(addr)
        if region is None:
            raise ParseError("address is not mapped", addr if isinstance(addr, int) else None)
        offset = addr - region.start
        limit = max(0, limit)
        end = region.data.find(b"\0", offset, offset + limit + 1)
        if end < 0:
            if region.end - addr <= limit:
                raise ParseError("unterminated string at the end of the mapped memory", addr)
            raise LimitError(f"string longer than {limit} bytes", addr)
        return region.data[offset:end]

    # ------------------------------------------------------------------ iteration

    def ranges_in(self, ranges: Optional[Sequence[Tuple[int, int]]], *, executable: Optional[bool] = None,
                  ) -> List[Tuple[Region, int, int]]:
        """The parts of ``ranges`` (all memory when ``None``) inside regions, as ``(region, start, end)``.

        ``executable`` keeps only executable (True) or non-executable (False) regions.
        """
        spans = [(r.start, r.end) for r in self._regions] if ranges is None else list(ranges)
        merged: List[Tuple[int, int]] = []
        for lo, hi in sorted((lo, hi) for lo, hi in spans if isinstance(lo, int) and isinstance(hi, int) and hi > lo):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        out: List[Tuple[Region, int, int]] = []
        regions = self._regions
        for lo, hi in merged:
            for index in range(max(0, bisect.bisect_right(self._starts, lo) - 1), len(regions)):
                region = regions[index]
                if region.start >= hi:
                    break
                if region.end <= lo or not region.readable:
                    continue
                if executable is not None and region.executable != executable:
                    continue
                out.append((region, max(lo, region.start), min(hi, region.end)))
        return out

    def windows(self, start: int, end: int, slots: int = 65536) -> Iterator[Tuple[int, Tuple[int, ...]]]:
        """``(address, pointer values)`` of the aligned slots of ``[start, end)`` in windows of ``slots``.

        Consecutive windows of one region overlap by :data:`WINDOW_OVERLAP`
        slots, so a three-slot record that crosses a window boundary is
        whole in the next window.  The overlay is applied.  Each window is
        one ``struct.iter_unpack`` over a ``memoryview`` slice, never one
        call over the whole buffer.
        """
        if slots <= WINDOW_OVERLAP:
            raise ValueError("a window needs more slots than the overlap")
        size = self.ptrsize
        step = slots - WINDOW_OVERLAP
        for region, lo, hi in self.ranges_in([(start, end)]):
            lo += (-lo) % size
            count = (hi - lo) // size
            if count <= 0:
                continue
            base = lo - region.start
            view = memoryview(region.data)
            index = 0
            while index < count:
                take = min(slots, count - index)
                offset = base + index * size
                values = [value for (value,) in self._ptr.iter_unpack(view[offset:offset + take * size])]
                addr = lo + index * size
                if self.overlay is not None:
                    self.overlay.patch(addr, values, size)
                yield addr, tuple(values)
                if index + take >= count:
                    break
                index += step
