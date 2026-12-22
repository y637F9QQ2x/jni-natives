"""Finding ``JNINativeMethod`` tables in data.

An entry is three pointers, ``{name, signature, fnPtr}``.  The search reads
the pointer slots of the data ranges in windows (with the relocation
overlay applied), keeps the triples whose function pointer points into
executable memory and whose two string pointers are mapped (cheap integer
checks first, then the first byte of the signature), and only then reads
the strings and checks the JVMS name and descriptor rules.  A table is a
maximal run of entries three slots apart.

Strings, descriptors and entries are decoded at most once per address in
a run (:class:`ScanCache`), so data that points at the same long string
again and again costs one dictionary lookup per slot, and equal pointers
share one ``str`` and one :class:`MethodDescriptor`.  The text decoded in
one run is capped (:data:`DEFAULT_MAX_TEXT`).
"""

from __future__ import annotations

import bisect
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .errors import AnalysisCancelled, ParseError
from .jni import MAX_DESCRIPTOR, MAX_NAME, decode_mutf8, is_class_name, is_method_name, parse_method_descriptor
from .memory import MemoryImage
from .model import MethodDescriptor, MethodEntry, MethodTable, RegistrationRecord, ScanResult

__all__ = ["DEFAULT_MAX_ENTRIES", "DEFAULT_MAX_TABLES", "DEFAULT_MAX_TEXT", "ScanCache", "find_registration_records",
           "find_tables", "parse_table_at", "read_class_name", "read_entry"]

DEFAULT_MAX_ENTRIES = 200_000
DEFAULT_MAX_TABLES = 50_000
#: Bytes of string text one run decodes at most.
DEFAULT_MAX_TEXT = 64 << 20
#: Pointer slots per scan window.
WINDOW_SLOTS = 65536
#: Slots between two cancellation checks.
CANCEL_SLOTS = 1024
#: First bytes a method descriptor can start with (``(``, or ``!`` for a legacy fast native).
_SIGNATURE_START = frozenset(b"(!")

Cancel = Optional[Callable[[], bool]]
Progress = Optional[Callable[[str], None]]


class ScanCache:
    """What one run decoded, keyed by address: a pointer that is used again costs one lookup.

    ``text`` holds the decoded string at an address (``None`` when it is not
    valid modified UTF-8 within :data:`.jni.MAX_DESCRIPTOR` bytes) with its
    length in bytes; names, signatures (with their descriptor), class names
    and whole entries are kept the same way.  Once ``max_text`` bytes of
    text were decoded, new strings count as invalid and :attr:`notes` says so.
    """

    def __init__(self, image: MemoryImage, max_text: int = DEFAULT_MAX_TEXT) -> None:
        self.image = image
        self.max_text = max_text
        self.decoded = 0
        self.exhausted = False
        self._text: Dict[int, Optional[Tuple[str, int]]] = {}
        self._names: Dict[Tuple[int, bool], Optional[str]] = {}
        self._signatures: Dict[int, Optional[Tuple[str, MethodDescriptor]]] = {}
        self._classes: Dict[int, Optional[str]] = {}
        self._entries: Dict[Tuple[int, bool], Optional[MethodEntry]] = {}

    @property
    def notes(self) -> Tuple[str, ...]:
        if self.exhausted:
            return (f"strings were read up to {self.max_text >> 20} MiB of text (the string limit); "
                    "later strings were not read",)
        return ()

    def text(self, addr: int) -> Optional[Tuple[str, int]]:
        """``(text, length in bytes)`` of the string at ``addr``, or ``None``."""
        if addr in self._text:
            return self._text[addr]
        if self.exhausted:
            return None  # the limit was reached: later strings are not read (nor cached)
        found: Optional[Tuple[str, int]] = None
        try:
            raw = self.image.cstring(addr, MAX_DESCRIPTOR)
            if self.decoded + len(raw) > self.max_text:
                self.exhausted = True
                return None  # not cached: the limit, not the string, refused it
            self.decoded += len(raw)
            found = (decode_mutf8(raw, MAX_DESCRIPTOR), len(raw))
        except ParseError:
            found = None
        self._text[addr] = found
        return found

    def name(self, addr: int, lenient: bool = False) -> Optional[str]:
        """The method name at ``addr`` (JVMS 4.2.2, or any printable text when ``lenient``), or ``None``."""
        key = (addr, lenient)
        if key not in self._names:
            if not self.image.byte_at(addr):  # unmapped or empty
                self._names[key] = None
                return None
            found = self.text(addr)
            if found is None and self.exhausted:
                return None
            name = found[0] if found is not None and found[1] <= MAX_NAME else None
            self._names[key] = name if name is not None and is_method_name(name, lenient) else None
        return self._names[key]

    def signature(self, addr: int) -> Optional[Tuple[str, MethodDescriptor]]:
        """The method descriptor at ``addr`` with its parsed form, or ``None``."""
        if addr not in self._signatures:
            if self.image.byte_at(addr) not in _SIGNATURE_START:
                self._signatures[addr] = None
                return None
            found = self.text(addr)
            if found is None and self.exhausted:
                return None
            parsed: Optional[Tuple[str, MethodDescriptor]] = None
            if found is not None:
                try:
                    parsed = (found[0], parse_method_descriptor(found[0]))
                except ParseError:
                    parsed = None
            self._signatures[addr] = parsed
        return self._signatures[addr]

    def class_name(self, addr: int) -> Optional[str]:
        """The class name string at ``addr`` (as ``FindClass`` takes it), or ``None``."""
        if addr not in self._classes:
            if not self.image.byte_at(addr):
                self._classes[addr] = None
                return None
            found = self.text(addr)
            if found is None and self.exhausted:
                return None
            self._classes[addr] = found[0] if found is not None and is_class_name(found[0]) else None
        return self._classes[addr]

    def entry(self, addr: int, lenient: bool = False) -> Optional[MethodEntry]:
        """The method entry at ``addr``, or ``None`` (bad data never raises)."""
        key = (addr, lenient)
        if key not in self._entries:
            try:
                name_ptr, sig_ptr, fn_ptr = self.image.ptrs(addr, 3)
            except ParseError:
                self._entries[key] = None
                return None
            self._entries[key] = self.triple(addr, name_ptr, sig_ptr, fn_ptr, lenient)
        return self._entries[key]

    def triple(self, addr: int, name_ptr: int, sig_ptr: int, fn_ptr: int, lenient: bool) -> Optional[MethodEntry]:
        """The entry the three pointer values at ``addr`` make, or ``None``."""
        code = self.image.code_address(fn_ptr)
        if code is None:
            return None
        signature = self.signature(sig_ptr)
        if signature is None:
            return None
        name = self.name(name_ptr, lenient)
        if name is None:
            return None
        return MethodEntry(addr, name, signature[0], signature[1], code[0], code[1], name_ptr, sig_ptr)


def read_class_name(image: MemoryImage, addr: int, cache: Optional[ScanCache] = None) -> Optional[str]:
    """The class name string at ``addr`` (``None`` when it is not a valid ``FindClass`` name)."""
    return (cache if cache is not None else ScanCache(image)).class_name(addr)


def read_entry(image: MemoryImage, addr: int, lenient: bool = False,
               cache: Optional[ScanCache] = None) -> Optional[MethodEntry]:
    """The method entry at ``addr``, or ``None`` (bad data never raises)."""
    return (cache if cache is not None else ScanCache(image)).entry(addr, lenient)


class _Bounds:
    """Sorted intervals for the cheap pointer checks."""

    def __init__(self, spans: Iterable[Tuple[int, int]]) -> None:
        spans = sorted(spans)
        self.starts = [lo for lo, _hi in spans]
        self.ends = [hi for _lo, hi in spans]
        self.lo = self.starts[0] if spans else 0
        self.hi = max(self.ends) if spans else 0

    def __contains__(self, value: int) -> bool:
        if not self.lo <= value < self.hi:
            return False
        index = bisect.bisect_right(self.starts, value) - 1
        return index >= 0 and value < self.ends[index]


def _check(should_cancel: Cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise AnalysisCancelled("cancelled")


def find_tables(image: MemoryImage, ranges: Optional[Sequence[Tuple[int, int]]], max_bytes: int = 512 << 20,
                max_entries: int = DEFAULT_MAX_ENTRIES, max_tables: int = DEFAULT_MAX_TABLES,
                should_cancel: Cancel = None, progress: Progress = None,
                cache: Optional[ScanCache] = None) -> ScanResult:
    """Every method table in ``ranges`` (all of the image when ``None``), scanning at most ``max_bytes``.

    Cancellation is polled every :data:`CANCEL_SLOTS` slots.
    """
    cache = cache if cache is not None else ScanCache(image)
    size = image.ptrsize
    stride = 3 * size
    mapped = _Bounds((r.start, r.end) for r in image.regions)
    code = _Bounds((r.start, r.end) for r in image.regions if r.executable)
    thumb = image.thumb
    code_lo, code_hi = code.lo, code.hi
    entries: Dict[int, MethodEntry] = {}
    scanned = 0
    truncated = False
    notes: List[str] = []
    spans = image.ranges_in(ranges)
    total = sum(hi - lo for _r, lo, hi in spans)
    for _region, lo, hi in spans:
        if truncated:
            break
        for start, values in image.windows(lo, hi, WINDOW_SLOTS):
            _check(should_cancel)
            if scanned >= max_bytes:
                truncated = True
                notes.append(f"the scan stopped after {max_bytes >> 20} MiB (the data scan limit)")
                break
            count = len(values)
            scanned += min(count * size, max(0, hi - start))
            if progress is not None:
                progress(f"Scanning data ({min(scanned, total) >> 10} of {total >> 10} KiB)")
            for index in range(count - 2):
                if not index % CANCEL_SLOTS and index:
                    _check(should_cancel)
                fn_ptr = values[index + 2]
                # the inline range check rejects most slots without a method call
                if (code_lo <= fn_ptr < code_hi and fn_ptr in code) or \
                        (thumb and fn_ptr & 1 and code_lo <= fn_ptr - 1 < code_hi and fn_ptr - 1 in code):
                    name_ptr = values[index]
                    sig_ptr = values[index + 1]
                    if name_ptr in mapped and sig_ptr in mapped:
                        addr = start + index * size
                        entry = cache.triple(addr, name_ptr, sig_ptr, fn_ptr, False)
                        if entry is not None:
                            entries[addr] = entry
                            if len(entries) >= max_entries:
                                truncated = True
                                notes.append(f"the scan stopped at {max_entries} entries")
                                break
            if truncated:
                break
    notes.extend(cache.notes)
    tables: List[MethodTable] = []
    taken: Set[int] = set()
    for addr in sorted(entries):
        if addr in taken:
            continue
        if len(tables) >= max_tables:
            truncated = True
            notes.append(f"the scan stopped at {max_tables} tables")
            break
        run = []
        cursor = addr
        while cursor in entries and cursor not in taken:
            run.append(entries[cursor])
            taken.add(cursor)
            cursor += stride
        # entries that overlap the run at another phase are not tables of their own
        for skip in range(addr + size, cursor, size):
            taken.add(skip)
        tables.append(MethodTable(addr, tuple(run), "scan"))
    return ScanResult(tuple(tables), scanned, truncated, tuple(notes))


def parse_table_at(image: MemoryImage, addr: int, count: Optional[int] = None, lenient: bool = False,
                   max_entries: int = 4096, origin: str = "call", cache: Optional[ScanCache] = None) -> MethodTable:
    """The table at ``addr``: exactly ``count`` entries (all must be valid), or the valid run (without a count).

    At most ``max_entries`` entries are read; an empty or invalid table
    raises :class:`ParseError`.
    """
    if count is not None and (not isinstance(count, int) or count <= 0):
        raise ParseError(f"invalid entry count {count!r}", addr if isinstance(addr, int) else None)
    if not isinstance(addr, int) or addr % image.ptrsize:
        raise ParseError("a method table starts at a pointer-aligned address", addr if isinstance(addr, int) else None)
    cache = cache if cache is not None else ScanCache(image)
    wanted = min(count, max_entries) if count is not None else max_entries
    stride = 3 * image.ptrsize
    entries: List[MethodEntry] = []
    for index in range(wanted):
        entry = cache.entry(addr + index * stride, lenient)
        if entry is None:
            if count is not None:
                raise ParseError(f"entry {index} of {count} is not a JNINativeMethod", addr + index * stride)
            break
        entries.append(entry)
    if not entries:
        raise ParseError("no JNINativeMethod entry here", addr)
    return MethodTable(addr, tuple(entries), origin)


def find_registration_records(image: MemoryImage, ranges: Optional[Sequence[Tuple[int, int]]],
                              table_starts: Iterable[int], should_cancel: Cancel = None,
                              max_bytes: int = 512 << 20, cache: Optional[ScanCache] = None,
                              notes: Optional[List[str]] = None) -> Tuple[RegistrationRecord, ...]:
    """Data records ``[className ptr][table ptr]``: a class-name pointer right before a pointer to a table.

    ``table_starts`` are the addresses a record may point at (the entries of
    the scanned tables).  At most one record per target is kept: the first,
    at the lowest address (the one the map uses), so the result is never
    longer than ``table_starts``.  Class names are read once per pointer
    (failures included); when the scan stops at ``max_bytes`` a note is
    added to ``notes``.
    """
    starts = frozenset(table_starts)
    if not starts:
        return ()
    cache = cache if cache is not None else ScanCache(image)
    size = image.ptrsize
    found: Dict[int, RegistrationRecord] = {}
    hinted: Set[int] = set()
    scanned = 0
    for _region, lo, hi in image.ranges_in(ranges):
        for start, values in image.windows(lo, hi, WINDOW_SLOTS):
            _check(should_cancel)
            scanned += len(values) * size
            if scanned > max_bytes:
                if notes is not None:
                    notes.append(f"the search for [class name][table] records stopped after {max_bytes >> 20} MiB "
                                 "(the data scan limit)")
                return tuple(found[a] for a in sorted(found))
            for index in range(1, len(values)):
                if not index % CANCEL_SLOTS:
                    _check(should_cancel)
                target = values[index]
                if target in starts and target not in hinted:  # only the first record of a target is used
                    addr = start + (index - 1) * size
                    name = cache.class_name(values[index - 1])
                    if name is not None:
                        found[addr] = RegistrationRecord(addr, name, target)
                        hinted.add(target)
    return tuple(found[a] for a in sorted(found))
