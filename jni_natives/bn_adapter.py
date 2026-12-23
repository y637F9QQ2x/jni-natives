"""Binary Ninja glue: turn a view into core inputs, read registration calls from the IL and apply the map."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core.elf import ElfInfo, image_limit, parse_elf
from .core.errors import AnalysisCancelled, ParseError
from .core.jni import (ENV_REGISTER_VIA, ENV_SLOTS, TYPE_NAMES, WrapperSpec, decode_export, fallback_source,
                       wrapper_role)
from .core.memory import MemoryImage, Region
from .core.model import (Arg, CallerArgs, ConstArg, ExportName, FindClassArg, LoadArg, MethodTable, NativeMap,
                         NativeMethod, ParamArg, RegisterCall, RelocSummary, UnknownArg, Unresolved, has_param)
from .core.relocs import overlay_for_elf
from .core.report import (entry_comment, function_comment, merge_comment, methods_by_function, site_comment,
                          unresolved_comment)

__all__ = [
    "ApplyOptions", "ApplySummary", "LOGGER_NAME", "STATE_KEY", "STATE_VERSION", "TAG_TYPE", "ViewSymbols",
    "apply_map", "callers_of", "candidate_functions", "ensure_types", "image_from_view", "is_default_name",
    "is_external", "is_pe_x86", "jlong_type", "load_state", "log", "raw_reader", "registration_calls",
    "relocation_overlay", "scan_ranges", "show_message", "show_report", "ui_enabled", "view_arch", "view_format",
    "view_symbols",
]

LOGGER_NAME = "JNI Native Map"
STATE_KEY = "jni_natives.state"
STATE_VERSION = 2
TAG_TYPE = "JNI Native"
TAG_ICON = "J"
#: Most bytes read from a view (and at most four times the file plus 1 MiB, see :func:`.core.elf.image_limit`).
MAX_IMAGE_BYTES = 512 << 20
MAX_LOGGED_ERRORS = 20
#: Functions whose IL is read in one run.
MAX_CANDIDATES = 4096
#: MLIL instructions read per function.
MAX_IL_INSTRUCTIONS = 50_000
#: Steps a value is followed back through SSA definitions.
SSA_DEPTH = 8
#: JNI_OnLoad's callees are followed this many calls deep, at most ONLOAD_FUNCTIONS functions.
ONLOAD_DEPTH = 3
ONLOAD_FUNCTIONS = 256
#: Callers of one helper whose arguments are read, and references to it that are looked at.
MAX_CALLERS = 64
MAX_REFS = 1024
#: Parameters read per call.
MAX_PARAMS = 16

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]

_CODE_SECTIONS = (".text", "__text", ".plt", ".plt.got", ".plt.sec", "__stubs", "__stub_helper", ".init", ".fini",
                  "CODE", ".got", ".got.plt", "__got", "__la_symbol_ptr", "__nl_symbol_ptr", ".idata", ".edata",
                  ".pdata", ".xdata", ".eh_frame", ".eh_frame_hdr", ".gcc_except_table", ".dynsym", ".dynstr",
                  ".rela.dyn", ".rela.plt", ".rel.dyn", ".rel.plt", ".relr.dyn", ".gnu.hash", ".hash", ".symtab",
                  ".strtab", ".dynamic", ".ARM.exidx", ".ARM.extab", ".note.gnu.build-id", ".gnu.version",
                  ".gnu.version_r", ".gnu.version_d", ".interp")
_CALLS = frozenset({"MLIL_CALL", "MLIL_TAILCALL", "MLIL_CALL_UNTYPED", "MLIL_TAILCALL_UNTYPED"})
_CONST_TYPES = ("ConstantValue", "ConstantPointerValue")
_EXTERNAL_SYMBOLS = ("ImportedFunctionSymbol", "ImportAddressSymbol", "ExternalSymbol", "ImportedDataSymbol")


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


def _check_cancel(cancelled: Cancelled) -> None:
    if cancelled is not None and cancelled():
        raise AnalysisCancelled("cancelled")


# --------------------------------------------------------------------------- view -> core inputs


def view_arch(bv) -> Tuple[int, bool]:
    """``(pointer size, big endian)`` of the view (8 / little endian when unknown)."""
    size = getattr(bv, "address_size", None)
    if size not in (4, 8):
        size = getattr(getattr(bv, "arch", None), "address_size", None)
    if size not in (4, 8):
        size = 8
    return int(size), getattr(bv, "endianness", None) == bn.Endianness.BigEndian


def arch_name(bv) -> str:
    return str(getattr(getattr(bv, "arch", None), "name", "") or "").lower()


def view_format(bv) -> str:
    """The binary format of ``bv`` (the parent view's type when ``bv`` is the analysis view)."""
    for view in (bv, getattr(bv, "parent_view", None)):
        name = str(getattr(view, "view_type", "") or "")
        if name and name.lower() != "raw":
            return name
    return str(getattr(bv, "view_type", "") or "")


def is_pe_x86(bv) -> bool:
    """A 32-bit x86 Windows view: ``__stdcall`` prototypes and decorated ``_Java_...@N`` exports."""
    platform = str(getattr(getattr(bv, "platform", None), "name", "") or "").lower()
    windows = view_format(bv).lower() in ("pe", "coff") or platform.startswith("windows")
    return windows and arch_name(bv) == "x86"


def _is_arm32(bv) -> bool:
    name = arch_name(bv)
    return view_arch(bv)[0] == 4 and (name.startswith("arm") or name.startswith("thumb"))


#: Bytes read from the view in one call (cancellation is polled, and progress told, between two reads).
READ_CHUNK = 16 << 20


def _read_progress(progress: Progress, total: int, max_bytes: int) -> None:
    if progress is not None:
        progress(f"Reading the view ({total >> 20} of at most {max_bytes >> 20} MiB)")


def _read_segment(bv, start: int, length: int, cancelled: Cancelled, progress: Progress = None, total: int = 0,
                  max_bytes: int = 0) -> bytes:
    """``bv.read(start, length)`` in :data:`READ_CHUNK` pieces; a short piece ends the segment (as one read
    stops at the first unreadable byte).  ``progress`` is told before each piece after the first, with
    ``total`` (the bytes read before this segment) plus the bytes of this segment read so far."""
    if length <= READ_CHUNK:
        return bytes(bv.read(start, length) or b"")
    parts: List[bytes] = []
    done = 0
    while done < length:
        _check_cancel(cancelled)
        if done:
            _read_progress(progress, total + done, max_bytes)
        size = min(READ_CHUNK, length - done)
        piece = bytes(bv.read(start + done, size) or b"")
        parts.append(piece)
        done += len(piece)
        if len(piece) < size:
            break
    return b"".join(parts)


def image_from_view(bv, max_bytes: Optional[int] = None, *, cancelled: Cancelled = None, progress: Progress = None,
                    notes: Optional[List[str]] = None) -> MemoryImage:
    """Read every segment of ``bv`` (the whole view when it has none) into a :class:`MemoryImage`.

    Only the file-backed start of a segment is read (its ``data_length``):
    the zero-filled tail of a ``.bss``-like segment holds no tables, and
    reading it could make a tiny file cost gigabytes.  At most ``max_bytes``
    are read: by default :data:`MAX_IMAGE_BYTES`, and no more than four times
    the file plus 1 MiB (segments that map the same file bytes again and
    again cannot make the image larger); the segments past the limit are
    skipped with a warning, also added to ``notes``.  ``cancelled`` is polled
    and ``progress`` told between segments and between the 16 MiB pieces of
    a large one.
    """
    if max_bytes is None:
        reader = raw_reader(bv)
        max_bytes = min(MAX_IMAGE_BYTES, image_limit(reader[1])) if reader is not None else MAX_IMAGE_BYTES
    ptrsize, big_endian = view_arch(bv)
    regions: List[Region] = []
    total = 0
    segments = list(getattr(bv, "segments", None) or [])
    spans = [(s.start, s.end, bool(getattr(s, "readable", True)), bool(getattr(s, "writable", False)),
              bool(getattr(s, "executable", False)), getattr(s, "data_length", None)) for s in segments]
    if not spans:
        spans = [(bv.start, bv.end, True, True, False, None)]
    skipped = 0
    for start, end, readable, writable, executable, backed in spans:
        _check_cancel(cancelled)
        length = end - start
        if isinstance(backed, int) and not isinstance(backed, bool) and 0 <= backed < length:
            length = backed
        if length <= 0 or not readable:
            continue
        if total + length > max_bytes:
            log("warn", f"the view is larger than {max_bytes:#x} bytes; the segment at {start:#x} is not read")
            skipped += 1
            continue
        _read_progress(progress, total, max_bytes)
        data = _read_segment(bv, start, length, cancelled, progress, total, max_bytes)
        total += len(data)
        regions.append(Region(start, data, "", readable, writable, executable))
    if skipped and notes is not None:
        notes.append(f"the view was read up to {max_bytes:#x} bytes (the limit is {MAX_IMAGE_BYTES >> 20} MiB and "
                     f"at most four times the file plus 1 MiB); {skipped} segments past it were not read")
    return MemoryImage(regions, ptrsize=ptrsize, big_endian=big_endian, thumb=_is_arm32(bv))


def scan_ranges(bv) -> Optional[List[Tuple[int, int]]]:
    """The data ranges to search: data sections, or every non-executable segment when there are no sections.

    ``None`` means all memory (a view without segments or sections).
    """
    sections = dict(getattr(bv, "sections", None) or {})
    out = []
    for name, section in sections.items():
        semantics = getattr(section, "semantics", None)
        if semantics in (bn.SectionSemantics.ReadOnlyCodeSectionSemantics,
                         bn.SectionSemantics.ExternalSectionSemantics):
            continue
        if str(name) in _CODE_SECTIONS or str(name).lower() in ("extern", ".extern"):
            continue
        out.append((section.start, section.end))
    if sections:
        return out
    segments = [s for s in (getattr(bv, "segments", None) or []) if not getattr(s, "executable", False)]
    if segments:
        return [(s.start, s.end) for s in segments]
    return None


def raw_reader(bv) -> Optional[Tuple[Callable[[int, int], bytes], int]]:
    """``(read(offset, size), file size)`` for the file behind ``bv`` (its raw parent view)."""
    raw = getattr(bv, "parent_view", None)
    if raw is None:
        getter = getattr(bv, "get_view_of_type", None)
        try:
            raw = getter("Raw") if callable(getter) else None
        except Exception:  # no raw view
            raw = None
    if raw is None:
        return None
    start = getattr(raw, "start", 0)
    end = getattr(raw, "end", 0)
    if not isinstance(start, int) or not isinstance(end, int) or end <= start:
        return None

    def read(offset: int, size: int) -> bytes:
        return raw.read(start + offset, size) or b""

    return read, end - start


def rebase_delta(bv) -> int:
    base = getattr(bv, "image_base", 0)
    original = getattr(bv, "original_image_base", base)
    if not isinstance(base, int) or not isinstance(original, int):
        return 0
    return base - original


#: Load segments compared with the view, and bytes compared at the start of each.
REBASE_SAMPLES = 16
REBASE_BYTES = 64


def _rebase_score(image: MemoryImage, info: ElfInfo, read: Callable[[int, int], bytes], delta: int) -> int:
    """How many load segments start in the view, ``delta`` above their link address, with the file's bytes."""
    score = 0
    for segment in info.loads[:REBASE_SAMPLES]:
        size = min(REBASE_BYTES, segment.filesz)
        if size < 16:
            continue
        try:
            in_view = image.read(segment.vaddr + delta, size)
            in_file = bytes(read(segment.offset, size) or b"")
        except Exception:  # an unmapped address or an unreadable file proves nothing
            continue
        score += in_view == in_file
    return score


def checked_delta(bv, image: MemoryImage, info: ElfInfo, read: Callable[[int, int], bytes]
                  ) -> Tuple[int, Tuple[str, ...]]:
    """The rebase of the view from the file's link addresses, and a note when two measures disagree.

    The view's image bases give one value; its lowest segment minus the lowest
    load address gives another.  When they differ, the one at which the
    file's bytes are found in the view is used.
    """
    declared = rebase_delta(bv)
    starts = [s.start for s in (getattr(bv, "segments", None) or []) if isinstance(getattr(s, "start", None), int)]
    if not starts or not info.loads:
        return declared, ()
    measured = min(starts) - min(segment.vaddr for segment in info.loads)
    if measured == declared:
        return declared, ()
    chosen = measured if _rebase_score(image, info, read, measured) > _rebase_score(image, info, read, declared) \
        else declared
    return chosen, (f"the view's image base gives a rebase of {declared:#x} and its lowest segment {measured:#x}; "
                    f"{chosen:#x} matches the file and is used",)


def relocation_overlay(bv, image: MemoryImage, cancelled: Cancelled = None
                       ) -> Tuple[MemoryImage, Optional[RelocSummary]]:
    """``image`` with the values of the file's Android packed and RELR relocations (ELF views only)."""
    if view_format(bv).upper() != "ELF":
        return image, None
    reader = raw_reader(bv)
    if reader is None:
        return image, RelocSummary(notes=("the raw file is not available; packed relocations were not read",))
    read, size = reader
    try:
        info = parse_elf(read, size)
        delta, notes = checked_delta(bv, image, info, read)
        overlay, summary = overlay_for_elf(info, read, image, delta, should_cancel=cancelled)
    except ParseError as exc:
        return image, RelocSummary(notes=(f"the ELF headers could not be read ({exc}); packed relocations were "
                                          "not read",))
    for note in summary.notes:
        if note.endswith("relocations were decoded"):  # a source cut short by bad data (its prefix is kept)
            log("warn", note)
    if notes:
        summary = RelocSummary(summary.sources, summary.delta, notes + summary.notes)
    return image.with_overlay(overlay), summary


# --------------------------------------------------------------------------- symbols


def _symbols_of_type(bv, kind) -> List:
    getter = getattr(bv, "get_symbols_of_type", None)
    if not callable(getter):
        return []
    try:
        return list(getter(kind) or [])
    except Exception as exc:  # an API difference must not stop the analysis
        log("debug", f"get_symbols_of_type({kind!r}) failed: {exc}")
        return []


def _names(symbol) -> List[str]:
    out = []
    for attr in ("raw_name", "name", "full_name", "short_name"):
        value = getattr(symbol, attr, None)
        if isinstance(value, str) and value and value not in out:
            out.append(value)
    return out


@dataclass
class ViewSymbols:
    exports: List[ExportName] = field(default_factory=list)
    onload: List[int] = field(default_factory=list)
    #: address -> registration role, for wrapper functions, imports and import slots
    wrappers: Dict[int, WrapperSpec] = field(default_factory=dict)


#: Symbols handled between two cancellation checks (and progress reports) in :func:`view_symbols`.
SYMBOL_STEP = 1024


def view_symbols(bv, named_by_plugin: Iterable[int] = (), *, cancelled: Cancelled = None,
                 progress: Progress = None) -> ViewSymbols:
    """The ``Java_`` exports, ``JNI_OnLoad`` and the registration wrappers of the view.

    Only symbols a loader defined count as exports, so the names this
    plugin gives functions are not read back as exports.  Each function
    symbol's address, names and auto flag are read once (the wrapper pass
    reuses them); ``cancelled`` is polled, and ``progress`` told, every
    :data:`SYMBOL_STEP` symbols.
    """
    ours = set(named_by_plugin)
    pe_x86 = is_pe_x86(bv)
    macho = view_format(bv).lower() in ("mach-o", "macho")
    result = ViewSymbols()
    seen: Set[Tuple[int, str]] = set()
    functions = _symbols_of_type(bv, bn.SymbolType.FunctionSymbol)
    read: List[Tuple[int, List[str]]] = []
    for index, symbol in enumerate(functions):
        if not index % SYMBOL_STEP:
            _check_cancel(cancelled)
            if progress is not None and index:
                progress(f"Reading symbols ({index}/{len(functions)})")
        address = getattr(symbol, "address", None)
        if not isinstance(address, int):
            continue
        names = _names(symbol)
        read.append((address, names))
        if any(n.lstrip("_").startswith("JNI_OnLoad") for n in names) and address not in result.onload:
            result.onload.append(address)
        if getattr(symbol, "auto", True) and address not in ours:
            for name in names:
                export = decode_export(name, address, pe_x86, macho)
                if export is not None:
                    if (address, export.symbol) not in seen:
                        seen.add((address, export.symbol))
                        result.exports.append(export)
                    break

    def wrapper(address: int, names: Sequence[str]) -> None:
        if address in result.wrappers:
            return
        for name in names:
            spec = wrapper_role(name)
            if spec is not None:
                result.wrappers[address] = spec
                return

    for index, (address, names) in enumerate(read):
        if not index % SYMBOL_STEP:
            _check_cancel(cancelled)
        wrapper(address, names)
    for kind in (bn.SymbolType.ImportedFunctionSymbol, bn.SymbolType.ImportAddressSymbol,
                 bn.SymbolType.ExternalSymbol, bn.SymbolType.LibraryFunctionSymbol):
        for index, symbol in enumerate(_symbols_of_type(bv, kind)):
            if not index % SYMBOL_STEP:
                _check_cancel(cancelled)
            address = getattr(symbol, "address", None)
            if isinstance(address, int) and address not in result.wrappers:
                wrapper(address, _names(symbol))
    return result


def is_external(bv) -> Callable[[int], bool]:
    """A predicate: ``addr`` is an import, extern or stub (no name or type is applied there)."""
    cache: Dict[int, bool] = {}

    def check(addr: int) -> bool:
        if addr not in cache:
            symbol = bv.get_symbol_at(addr)
            kind = getattr(getattr(symbol, "type", None), "name", "")
            func = bv.get_function_at(addr)
            segment = bv.get_segment_at(addr)
            cache[addr] = kind in _EXTERNAL_SYMBOLS or bool(func is not None and getattr(func, "is_thunk", False)) or \
                (segment is not None and not getattr(segment, "executable", False))
        return cache[addr]

    return check


# --------------------------------------------------------------------------- candidate functions


def _function(ref) -> Optional[object]:
    return getattr(ref, "function", None)


def _callees(bv, func, limit: Optional[int] = None, cut: Optional[Set[int]] = None) -> List[object]:
    """The functions ``func`` calls, each once (a callee called from many sites is looked up once), at most
    ``limit`` (:data:`ONLOAD_FUNCTIONS`); ``func``'s start is added to ``cut`` when other callee addresses were
    left unread."""
    limit = ONLOAD_FUNCTIONS if limit is None else limit
    try:
        addresses = list(getattr(func, "callee_addresses", None) or [])
    except Exception as exc:  # no call information for this function
        log("debug", f"no callees for {getattr(func, 'start', 0):#x}: {exc}")
        return []
    out = []
    unique = list(dict.fromkeys(a for a in addresses if isinstance(a, int)))
    for index, address in enumerate(unique):
        callee = bv.get_function_at(address)
        if callee is not None:
            out.append(callee)
            if len(out) >= limit:
                # cut only when one more of the remaining addresses is a function (as callers_of finds one more)
                if cut is not None and any(bv.get_function_at(a) is not None for a in unique[index + 1:]):
                    cut.add(getattr(func, "start", 0))
                break
    return out


def _limit_notes(texts: Sequence[str], notes: Optional[List[str]]) -> None:
    """Log each limit note at warn level and add it to ``notes``."""
    for text in texts:
        log("warn", text)
        if notes is not None:
            notes.append(text)


def candidate_functions(bv, tables: Sequence[MethodTable], symbols: ViewSymbols, *,
                        cancelled: Cancelled = None, notes: Optional[List[str]] = None) -> List[object]:
    """The functions whose IL is read, at most 4096: code that references a table and the functions it calls,
    ``JNI_OnLoad`` and its callees (three calls deep, at most 256 functions) and the callers of the registration
    wrappers.  Every function is looked at once, however many references lead to it.  A limit that leaves
    functions out is logged at warn level and noted in ``notes``."""
    found: Dict[int, object] = {}
    refused: Set[int] = set()
    cut: Set[int] = set()

    def add(func) -> None:
        start = getattr(func, "start", None)
        if isinstance(start, int) and start not in found:
            if len(found) < MAX_CANDIDATES:
                found[start] = func
            else:
                refused.add(start)

    referencing: Dict[int, object] = {}
    for table in tables:
        _check_cancel(cancelled)
        length = max(1, 3 * len(table.entries) * view_arch(bv)[0])
        for count, ref in enumerate(bv.get_code_refs(table.address, length)):
            if count and not count % 1024:
                _check_cancel(cancelled)
            func = _function(ref)
            start = getattr(func, "start", None)
            if func is not None and isinstance(start, int) and start not in referencing:
                referencing[start] = func
                add(func)
    # a helper such as registerNativeMethods(env, name, table, n) is called by the code that references the table
    for index, func in enumerate(list(referencing.values())[:MAX_CANDIDATES]):
        if not index % 64:
            _check_cancel(cancelled)
        for callee in _callees(bv, func, cut=cut):
            add(callee)
    queue: Deque[Tuple[object, int]] = deque()
    queued: Set[int] = set()
    for address in symbols.onload:
        func = bv.get_function_at(address)
        if func is not None and isinstance(getattr(func, "start", None), int) and func.start not in queued:
            queued.add(func.start)
            queue.append((func, 0))
    visited: Set[int] = set()
    while queue and len(visited) < ONLOAD_FUNCTIONS:
        _check_cancel(cancelled)
        func, depth = queue.popleft()
        visited.add(func.start)
        add(func)
        if depth >= ONLOAD_DEPTH:
            continue
        for callee in _callees(bv, func, cut=cut):
            start = getattr(callee, "start", None)
            if isinstance(start, int) and start not in queued:
                queued.add(start)
                queue.append((callee, depth + 1))
    left = len(queue)  # JNI_OnLoad callees past the ONLOAD_FUNCTIONS limit
    for address in symbols.wrappers:
        _check_cancel(cancelled)
        for count, ref in enumerate(bv.get_code_refs(address)):
            if count and not count % 1024:
                _check_cancel(cancelled)
            func = _function(ref)
            if func is not None:
                add(func)
    texts = []
    if refused:
        texts.append(f"the IL of at most {MAX_CANDIDATES} functions is read; {len(refused)} more functions that "
                     "may register native methods were not read")
    if left:
        texts.append(f"JNI_OnLoad was followed through {ONLOAD_FUNCTIONS} functions; {left} more of its callees "
                     "were not followed")
    if cut:
        texts.append(f"{len(cut)} functions call more than {ONLOAD_FUNCTIONS} functions; only the first "
                     f"{ONLOAD_FUNCTIONS} callees of each were followed")
    _limit_notes(texts, notes)
    return list(found.values())


# --------------------------------------------------------------------------- MLIL evidence


def _op(instr) -> str:
    """The operation name without ``_SSA`` (``MLIL_CALL_SSA`` and ``MLIL_CALL`` are read alike)."""
    try:
        name = instr.operation.name
    except Exception:  # an expression the core refuses to describe
        return ""
    return name[:-4] if name.endswith("_SSA") else name


def _attr(instr, name: str):
    try:
        return getattr(instr, name)
    except Exception:  # an operand the core cannot give
        return None


def _int(value) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _register_value(value) -> Optional[int]:
    kind = getattr(getattr(value, "type", None), "name", "")
    if kind in _CONST_TYPES:
        return _int(getattr(value, "value", None))
    return None


class _Evaluator:
    """Reads registration calls and their arguments from one view's Medium Level IL (SSA form)."""

    def __init__(self, bv, wrappers: Dict[int, WrapperSpec]) -> None:
        self.bv = bv
        self.ptrsize = view_arch(bv)[0]
        self.wrappers = wrappers
        self.slots = {name: index * self.ptrsize for name, index in ENV_SLOTS.items()}
        self.by_offset = {offset: name for name, offset in self.slots.items()}
        self._il: Dict[int, Tuple[object, List]] = {}
        self._by_site: Dict[int, Dict[int, List]] = {}
        # what the limits and failures of this run left out (reported once, by registration_calls)
        self.il_capped: Set[int] = set()
        self.failed: Dict[int, str] = {}
        self.refs_capped: Set[int] = set()
        self.callers_capped: Set[int] = set()

    # -- IL access
    def calls(self, func) -> List:
        """The call instructions of ``func`` (empty when it has no IL)."""
        start = getattr(func, "start", None)
        if start in self._il:
            return self._il[start][1]
        out: List = []
        ssa_func = None
        try:
            mlil = func.mlil
            if mlil is not None:
                ssa_func = _attr(mlil, "ssa_form")
                for count, instr in enumerate(mlil.instructions):
                    if count >= MAX_IL_INSTRUCTIONS:
                        log("debug", f"stopped reading the IL of {start:#x} after {MAX_IL_INSTRUCTIONS} instructions")
                        self.il_capped.add(start)
                        break
                    if _op(instr) in _CALLS:
                        out.append(instr)
        except Exception as exc:  # a function without IL is skipped (and listed)
            log("debug", f"no IL for the function at {start}: {exc}")
            if isinstance(start, int):
                self.failed.setdefault(start, str(exc))
        self._il[start] = (ssa_func, out)
        return out

    def _ssa_func(self, func):
        start = getattr(func, "start", None)
        if start not in self._il:
            self.calls(func)
        return self._il[start][0]

    # -- call targets
    def _target(self, dest) -> Optional[int]:
        op = _op(dest)
        if op in ("MLIL_CONST", "MLIL_CONST_PTR", "MLIL_IMPORT"):
            return _int(_attr(dest, "constant"))
        if op == "MLIL_EXTERN_PTR":
            base, offset = _int(_attr(dest, "constant")), _int(_attr(dest, "offset"))
            return base + (offset or 0) if base is not None else None
        if op == "MLIL_LOAD":
            src = _attr(dest, "src")
            if _op(src) in ("MLIL_CONST", "MLIL_CONST_PTR", "MLIL_IMPORT"):
                return _int(_attr(src, "constant"))
        return None

    def _is_deref(self, expr, ssa_func) -> bool:
        """``expr`` reads memory: a load, or a variable whose definition (followed through copies, and through
        every source of a phi) is a load.  The walk is iterative and visits at most a few dozen definitions."""
        pending = [expr]
        seen: Set[Tuple[str, int]] = set()
        steps = 0
        while pending:
            steps += 1
            if steps > 4 * SSA_DEPTH:
                return False
            item = pending.pop()
            op = _op(item)
            if op in ("MLIL_LOAD", "MLIL_LOAD_STRUCT"):
                continue
            if op != "MLIL_VAR" or ssa_func is None:
                return False
            variables = [_attr(item, "src")]
            while variables:
                ssa_var = variables.pop()
                key = (str(getattr(getattr(ssa_var, "var", None), "name", "") or repr(ssa_var)),
                       _int(getattr(ssa_var, "version", None)) or 0)
                if key in seen:
                    continue
                seen.add(key)
                definition = self._definition(ssa_func, ssa_var)
                def_op = _op(definition) if definition is not None else ""
                if def_op == "MLIL_SET_VAR":
                    pending.append(_attr(definition, "src"))
                elif def_op == "MLIL_VAR_PHI":
                    sources = _attr(definition, "src")
                    sources = list(sources)[:8] if isinstance(sources, (list, tuple)) else []
                    if not sources:
                        return False
                    variables.extend(sources)
                else:
                    return False
        return True

    def _definition(self, ssa_func, ssa_var):
        if ssa_func is None or ssa_var is None or not hasattr(ssa_var, "version"):
            return None
        try:
            return ssa_func.get_ssa_var_definition(ssa_var)
        except Exception:  # not an SSA variable of this function
            return None

    def env_slot(self, dest, ssa_func) -> Optional[str]:
        """The JNIEnv function a call target reads: ``(*env)->F`` as ``LOAD_STRUCT(deref, k)`` or
        ``LOAD(ADD(deref, k))``, also through a register the pointer was loaded into."""
        seen = 0
        while seen < SSA_DEPTH:
            seen += 1
            op = _op(dest)
            if op == "MLIL_LOAD_STRUCT":
                offset = _int(_attr(dest, "offset"))
                if offset in self.by_offset and self._is_deref(_attr(dest, "src"), ssa_func):
                    return self.by_offset[offset]
                return None
            if op == "MLIL_LOAD":
                address = _attr(dest, "src")
                if _op(address) != "MLIL_ADD":
                    return None
                for base, constant in ((_attr(address, "left"), _attr(address, "right")),
                                       (_attr(address, "right"), _attr(address, "left"))):
                    if _op(constant) == "MLIL_CONST":
                        offset = _int(_attr(constant, "constant"))
                        if offset in self.by_offset and self._is_deref(base, ssa_func):
                            return self.by_offset[offset]
                return None
            if op == "MLIL_VAR":
                definition = self._definition(ssa_func, _attr(dest, "src"))
                if definition is None or _op(definition) != "MLIL_SET_VAR":
                    return None
                dest = _attr(definition, "src")
                continue
            return None
        return None

    def classify(self, call, ssa_func) -> Tuple[str, Optional[str], Optional[WrapperSpec], Optional[int]]:
        """``(kind, env function, wrapper, target)``: kind is ``env``, ``wrapper``, ``direct`` or ``other``."""
        dest = _attr(call, "dest")
        target = self._target(dest)
        if target is not None:
            spec = self.wrappers.get(target)
            if spec is None:
                symbol = self.bv.get_symbol_at(target)
                for name in _names(symbol) if symbol is not None else []:
                    spec = wrapper_role(name)
                    if spec is not None:
                        break
            if spec is not None:
                return "wrapper", None, spec, target
            return "direct", None, None, target
        slot = self.env_slot(dest, ssa_func)
        if slot is not None:
            return "env", slot, None, None
        return "other", None, None, None

    # -- argument values
    def _params(self, call, func, count: int) -> List:
        params = _attr(call, "params")
        try:
            params = list(params) if params is not None else []
        except Exception:  # a call whose parameters the core cannot list
            params = []
        params = params[:MAX_PARAMS]
        site = _int(getattr(call, "address", None))
        while len(params) < count and site is not None:
            try:
                value = _register_value(func.get_parameter_at(site, None, len(params)))
            except Exception:  # no parameter information at this site
                value = None
            params.append(ConstArg(value) if value is not None else UnknownArg(
                f"Binary Ninja found no argument {len(params)} at {site:#x}"))
        return params

    def _parameter_index(self, func, var) -> Optional[int]:
        try:
            params = list(getattr(func, "parameter_vars", None) or [])
        except Exception:  # no parameter list
            return None
        for index, param in enumerate(params):
            if param == var:
                return index
        return None

    def value(self, expr, func, ssa_func, depth: int = 0) -> Arg:
        """The symbolic value of ``expr`` (an SSA expression of ``func``), followed at most 8 steps."""
        if isinstance(expr, (ConstArg, LoadArg, ParamArg, FindClassArg, UnknownArg)):
            return expr
        visited: Set[Tuple[str, int]] = set()
        while True:
            if depth > SSA_DEPTH:
                return UnknownArg(f"the value is computed in more than {SSA_DEPTH} steps")
            op = _op(expr)
            if op in ("MLIL_CONST", "MLIL_CONST_PTR", "MLIL_IMPORT"):
                constant = _int(_attr(expr, "constant"))
                return ConstArg(constant) if constant is not None else UnknownArg("a constant without a value")
            if op == "MLIL_EXTERN_PTR":
                constant = _int(_attr(expr, "constant"))
                if constant is None:
                    return UnknownArg("an external pointer without a value")
                return ConstArg(constant + (_int(_attr(expr, "offset")) or 0))
            if op in ("MLIL_ZX", "MLIL_SX", "MLIL_LOW_PART"):
                expr = _attr(expr, "src")
                depth += 1
                continue
            if op == "MLIL_ADD":
                left = self.value(_attr(expr, "left"), func, ssa_func, depth + 1)
                right = self.value(_attr(expr, "right"), func, ssa_func, depth + 1)
                if isinstance(left, ConstArg) and isinstance(right, ConstArg):
                    return ConstArg(left.value + right.value)
                return self._known(expr, "a sum that is not constant")
            if op in ("MLIL_LOAD", "MLIL_LOAD_STRUCT"):
                address = self.value(_attr(expr, "src"), func, ssa_func, depth + 1)
                if isinstance(address, ConstArg):
                    offset = _int(_attr(expr, "offset")) or 0 if op == "MLIL_LOAD_STRUCT" else 0
                    return LoadArg(address.value + offset)
                return self._known(expr, "a load from an address that is not constant")
            if op == "MLIL_VAR":
                ssa_var = _attr(expr, "src")
                version = _int(getattr(ssa_var, "version", None))
                var = getattr(ssa_var, "var", None)
                if version is None or var is None:
                    break
                key = (str(getattr(var, "name", "") or repr(var)), version)
                if key in visited:
                    return UnknownArg("a value defined in a loop")
                visited.add(key)
                if version == 0:
                    index = self._parameter_index(func, var)
                    if index is not None:
                        return ParamArg(index)
                    break
                definition = self._definition(ssa_func, ssa_var)
                if definition is None:
                    break
                def_op = _op(definition)
                if def_op == "MLIL_SET_VAR":
                    expr = _attr(definition, "src")
                    depth += 1
                    continue
                if def_op in _CALLS:
                    return self._call_result(definition, func, ssa_func, depth + 1)
                if def_op == "MLIL_VAR_PHI":
                    return UnknownArg("a value that depends on the path taken")
                break
            break
        return self._known(expr, f"a value that is not constant ({op.replace('MLIL_', '').lower() or 'unknown'})")

    @staticmethod
    def _known(expr, reason: str) -> Arg:
        """The constant Binary Ninja's dataflow gives ``expr``, else :class:`UnknownArg` with ``reason``."""
        constant = _register_value(_attr(expr, "value"))
        return ConstArg(constant) if constant is not None else UnknownArg(reason)

    def _call_result(self, call, func, ssa_func, depth: int) -> Arg:
        """The value a call returns, when it is ``FindClass`` or a reference to a class."""
        kind, slot, spec, _target = self.classify(call, ssa_func)
        role = spec.role if spec is not None else {"FindClass": "findclass", "NewGlobalRef": "ref",
                                                   "NewLocalRef": "ref", "GetObjectClass": "objectclass"}.get(slot)
        if role in ("findclass", "ref"):
            index = spec.clazz if spec is not None else 1
            params = self._params(call, func, index + 1)
            if index >= len(params):
                return UnknownArg("the class argument is missing")
            inner = self.value(params[index], func, ssa_func, depth + 1)
            return FindClassArg(inner) if role == "findclass" else inner
        if role == "objectclass":
            return UnknownArg("a class from GetObjectClass")
        return UnknownArg("the result of another call")

    # -- registration calls
    def registrations(self, func) -> List[RegisterCall]:
        out: List[RegisterCall] = []
        ssa_func = self._ssa_func(func)
        for call in self.calls(func):
            ssa_call = _attr(call, "ssa_form") or call
            kind, slot, spec, _target = self.classify(ssa_call, ssa_func)
            site = _int(getattr(call, "address", None))
            if site is None:
                continue
            if kind == "env" and slot == "RegisterNatives":
                clazz, methods, count, as_string, via = 1, 2, 3, False, ENV_REGISTER_VIA
            elif kind == "wrapper" and spec is not None and spec.role == "register":
                clazz, methods, count, as_string, via = spec.clazz, spec.methods, spec.count, spec.class_is_string, \
                    spec.label
            else:
                continue
            params = self._params(ssa_call, func, max(clazz, methods, count) + 1)
            values = [self.value(params[i], func, ssa_func) if i < len(params) else UnknownArg("missing argument")
                      for i in (clazz, methods, count)]
            out.append(RegisterCall(site, func.start, via, values[0], values[1], values[2], as_string))
        return out

    def call_arguments(self, func, site: int, target: int) -> Optional[CallerArgs]:
        """The arguments of the call to ``target`` at ``site`` in ``func``."""
        ssa_func = self._ssa_func(func)
        start = getattr(func, "start", None)
        if start not in self._by_site:
            index: Dict[int, List] = {}
            for call in self.calls(func):
                address = _int(getattr(call, "address", None))
                if address is not None:
                    index.setdefault(address, []).append(call)
            self._by_site[start] = index
        for call in self._by_site[start].get(site, ()):
            ssa_call = _attr(call, "ssa_form") or call
            if self._target(_attr(ssa_call, "dest")) != target:
                continue
            params = self._params(ssa_call, func, 4)
            return CallerArgs(site, func.start, tuple(self.value(p, func, ssa_func) for p in params))
        return None


def _probe_call_arguments(evaluator: _Evaluator, func, site: int, target: int) -> Optional[CallerArgs]:
    """:meth:`_Evaluator.call_arguments` for a caller past :data:`MAX_CALLERS`, read only to learn whether the
    limit left a caller out: an IL failure it meets is not recorded (that caller is not followed), and the IL
    it could not read is dropped from the cache so that a later read which is followed records it."""
    before = set(evaluator.failed)
    try:
        return evaluator.call_arguments(func, site, target)
    finally:
        for start in set(evaluator.failed) - before:
            del evaluator.failed[start]
            evaluator._il.pop(start, None)
            evaluator._by_site.pop(start, None)


def callers_of(bv, evaluator: _Evaluator, function: int, cancelled: Cancelled = None) -> List[CallerArgs]:
    """The calls of ``function`` (at most 64) with their arguments; ``cancelled`` is polled per reference.

    A limit that stops the walk is recorded on ``evaluator`` (see :func:`registration_calls`)."""
    out: List[CallerArgs] = []
    seen: Set[int] = set()
    for count, ref in enumerate(bv.get_code_refs(function)):
        _check_cancel(cancelled)
        if count >= MAX_REFS:
            log("debug", f"read the first {MAX_REFS} references to {function:#x} only")
            evaluator.refs_capped.add(function)
            break
        func = _function(ref)
        site = _int(getattr(ref, "address", None))
        if func is None or site is None or site in seen:
            continue
        seen.add(site)
        if len(out) >= MAX_CALLERS:
            args = _probe_call_arguments(evaluator, func, site, function)
        else:
            args = evaluator.call_arguments(func, site, function)
        if args is not None:
            if len(out) >= MAX_CALLERS:
                evaluator.callers_capped.add(function)  # one more caller than the limit: the rest are left out
                break
            out.append(args)
    return out


def registration_calls(bv, tables: Sequence[MethodTable], symbols: ViewSymbols, *, progress: Progress = None,
                       cancelled: Cancelled = None, functions: Optional[Sequence[object]] = None,
                       notes: Optional[List[str]] = None
                       ) -> Tuple[List[RegisterCall], Dict[int, List[CallerArgs]], List[Unresolved]]:
    """Every registration call in the candidate functions, the callers of the helpers they are in (two levels),
    and the functions whose IL could not be read (listed as unresolved, without a comment at them).

    Limits that leave functions, references or callers out are logged at
    warn level and noted in ``notes``."""
    evaluator = _Evaluator(bv, symbols.wrappers)
    if functions is None:
        functions = candidate_functions(bv, tables, symbols, cancelled=cancelled, notes=notes)
    calls: List[RegisterCall] = []
    for index, func in enumerate(functions):
        if not index % 32:
            _check_cancel(cancelled)
            if progress is not None:
                progress(f"Reading registration calls ({index}/{len(functions)} functions)")
        try:
            calls.extend(evaluator.registrations(func))
        except AnalysisCancelled:
            raise
        except Exception as exc:  # one broken function must not stop the run (it is listed)
            log("debug", f"the IL of {getattr(func, 'start', 0):#x} could not be read: {exc}")
            start = getattr(func, "start", None)
            if isinstance(start, int):
                evaluator.failed.setdefault(start, str(exc))
    callers: Dict[int, List[CallerArgs]] = {}
    pending = {call.function for call in calls if has_param(call.clazz) or has_param(call.methods) or
               has_param(call.count)}
    for _level in range(2):
        following: Set[int] = set()
        for function in sorted(pending):
            _check_cancel(cancelled)
            if function in callers:
                continue
            found = callers[function] = callers_of(bv, evaluator, function, cancelled)
            following.update(c.function for c in found if any(has_param(a) for a in c.args))
        pending = following
    texts = []
    if evaluator.il_capped:
        texts.append(f"the IL of {len(evaluator.il_capped)} functions was read up to {MAX_IL_INSTRUCTIONS} "
                     "instructions each; registration calls after that were not read")
    if evaluator.refs_capped:
        texts.append(f"{len(evaluator.refs_capped)} helpers have more than {MAX_REFS} references; only the first "
                     f"{MAX_REFS} of each were read")
    if evaluator.callers_capped:
        texts.append(f"{len(evaluator.callers_capped)} helpers have more than {MAX_CALLERS} callers; only the first "
                     f"{MAX_CALLERS} of each were followed")
    if evaluator.failed:
        texts.append(f"the IL of {len(evaluator.failed)} functions could not be read; they are listed as unresolved")
    _limit_notes(texts, notes)
    unresolved = [Unresolved(start, start, f"the IL of the function could not be read ({reason})", (), True)
                  for start, reason in sorted(evaluator.failed.items())]
    return calls, callers, unresolved


# --------------------------------------------------------------------------- types


def jlong_type(bv) -> str:
    """``jlong``, or ``int64_t`` when the view's ``jlong`` is not 8 bytes wide (an LP64 header on ILP32)."""
    try:
        existing = bv.get_type_by_name("jlong")
        width = getattr(existing, "width", None) if existing is not None else None
    except Exception:  # a type the API cannot describe
        return "jlong"
    return "int64_t" if isinstance(width, int) and width not in (0, 8) else "jlong"


# --------------------------------------------------------------------------- applying the map


@dataclass(frozen=True)
class ApplyOptions:
    name_functions: bool = True
    type_functions: bool = True
    type_tables: bool = True
    tag_functions: bool = True


@dataclass
class ApplySummary:
    functions_created: int = 0
    functions_named: int = 0
    names_kept: int = 0
    functions_typed: int = 0
    types_kept: int = 0
    types_defined: int = 0
    tables_typed: int = 0
    tables_kept: int = 0
    data_refs: int = 0
    comments: int = 0
    tags: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False

    def rows(self) -> List[Tuple[str, str]]:
        rows = [("Functions created", self.functions_created), ("Functions named", self.functions_named),
                ("Existing names kept", self.names_kept), ("Prototypes applied", self.functions_typed),
                ("Existing prototypes kept", self.types_kept), ("JNI types defined", self.types_defined),
                ("Method tables typed", self.tables_typed), ("Tables left as typed", self.tables_kept),
                ("Data references added", self.data_refs), ("Comments", self.comments), ("Tags", self.tags),
                (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", self.errors)]
        return [(label, str(value)) for label, value in rows]


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


def _error(summary: ApplySummary, text: str) -> None:
    summary.errors += 1
    if summary.errors <= MAX_LOGGED_ERRORS:
        log("warn", text)
    elif summary.errors == MAX_LOGGED_ERRORS + 1:
        log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")


def is_default_name(name: str) -> bool:
    """A name analysis generated (``sub_401000``, ``data_4010``, ``j_sub_...``)."""
    for prefix in ("sub_", "j_sub_", "data_", "fcn_", "func_", "nullsub_", "unknown_"):
        if name.startswith(prefix) and all(c in "0123456789abcdefABCDEF_" for c in name[len(prefix):]):
            return True
    return False


def ensure_types(bv, summary: ApplySummary) -> List[str]:
    """Define the JNI types the view lacks from the fallback declarations; returns the names defined.

    Types the view already has (Binary Ninja's own JNI types, or the
    user's) are never redefined.
    """
    missing = []
    for name in TYPE_NAMES:
        try:
            if bv.get_type_by_name(name) is None:
                missing.append(name)
        except Exception:  # treat an unreadable type as present: never overwrite it
            continue
    if not missing:
        return []
    try:
        parsed = bv.parse_types_from_string(fallback_source(missing))
    except Exception as exc:
        _error(summary, f"the fallback JNI types could not be parsed: {exc}")
        return []
    defined = []
    for name, type_obj in dict(getattr(parsed, "types", None) or {}).items():
        if str(name) not in missing:
            continue
        try:
            bv.define_user_type(name, type_obj)
            defined.append(str(name))
            summary.types_defined += 1
        except Exception as exc:
            _error(summary, f"could not define the type {name}: {exc}")
    return defined


def _query(bv, key: str) -> Tuple[bool, object]:
    try:
        return True, bv.query_metadata(key)
    except Exception:  # not stored
        return False, None


State = Dict[str, Dict[int, str]]
STATE_PARTS = ("named", "typed", "tables")


def _address_map(value: object) -> Dict[int, str]:
    """``{address: text}`` from a stored ``{"0x...": text}`` (anything malformed is dropped)."""
    if not isinstance(value, dict):
        return {}
    out: Dict[int, str] = {}
    for key, text in value.items():
        if not isinstance(key, str) or not key.startswith("0x") or not isinstance(text, str):
            continue
        try:
            address = int(key, 16)
        except ValueError:
            continue
        if 0 <= address < 1 << 64:
            out[address] = text
    return out


def load_state(bv) -> State:
    """What this plugin applied: ``named`` (address: name), ``typed`` (address: prototype) and ``tables``
    (address: type), each as it was applied.  Empty when missing, corrupt or of another version (a version 1
    state recorded only addresses, so it is not trusted)."""
    found, value = _query(bv, STATE_KEY)
    raw: Dict = {}
    if found and isinstance(value, dict):
        version = value.get("version")
        if isinstance(version, int) and not isinstance(version, bool) and version == STATE_VERSION:
            raw = value
    return {key: _address_map(raw.get(key)) for key in STATE_PARTS}


def _store_state(bv, state: State) -> None:
    stored: Dict[str, object] = {key: {f"{address:#x}": text for address, text in sorted(state[key].items())}
                                 for key in STATE_PARTS}
    stored["version"] = STATE_VERSION
    bv.store_metadata(STATE_KEY, stored)


class _Types:
    """Type objects, parsed once per run."""

    def __init__(self, bv) -> None:
        self.bv = bv
        self.cache: Dict[str, object] = {}

    def get(self, text: str):
        if text not in self.cache:
            try:
                self.cache[text], _name = self.bv.parse_type_string(text)
            except Exception:
                self.cache[text] = None
        return self.cache[text]


def _set_comment(target, addr: int, lines: Sequence[str], summary: ApplySummary) -> None:
    existing = target.get_comment_at(addr) or ""
    merged = merge_comment(existing, lines)
    if merged != existing:
        target.set_comment_at(addr, merged)
        summary.comments += 1


def _tag_type(bv):
    found = bv.get_tag_type(TAG_TYPE)
    return found if found is not None else bv.create_tag_type(TAG_TYPE, TAG_ICON)


def _function_for(bv, method: NativeMethod, summary: ApplySummary):
    func = bv.get_function_at(method.function)
    if func is not None:
        return func
    plat = getattr(bv, "platform", None)
    if plat is None:
        return None
    address = method.function
    if method.thumb:
        getter = getattr(plat, "get_associated_platform_by_address", None)
        if callable(getter):
            plat, address = getter(method.function | 1)
    func = bv.create_user_function(address, plat)
    if func is not None:
        summary.functions_created += 1
    return func


def _name_function(bv, func, name: str, named: Dict[int, str], summary: ApplySummary) -> bool:
    """Name ``func`` over an analysis-default name, or over the name this plugin gave it and nobody changed."""
    current = bv.get_symbol_at(func.start)
    if current is not None:
        if current.name == name:
            return False
        default = getattr(current, "auto", False) and is_default_name(current.name)
        if not default and named.get(func.start) != current.name:
            summary.names_kept += 1
            return False
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, func.start, name))
    summary.functions_named += 1
    return True


def _type_text(func) -> Optional[str]:
    current = getattr(func, "type", None)
    return str(current) if current is not None else None


def _type_function(bv, func, method: NativeMethod, typed: Dict[int, str], summary: ApplySummary) -> Optional[str]:
    """Apply the method's prototype unless the function has a user type this plugin did not set (or one that was
    changed since); returns the type as applied."""
    proto = method.prototype
    if proto is None:
        return None
    if getattr(func, "has_user_type", False) and (typed.get(func.start) is None or
                                                   typed.get(func.start) != _type_text(func)):
        summary.types_kept += 1
        return None
    ret = None
    if not proto.ret:
        current = getattr(func, "return_type", None)
        ret = str(current) if current is not None else ""
        if not ret:
            log("info", f"{method.jni_name or hex(func.start)}: the return type is unknown; no prototype applied")
            return None
    text = proto.render("jni_native", ret)
    try:
        type_obj, _name = bv.parse_type_string(text)
        func.set_user_type(type_obj)
    except Exception as exc:
        if ret is not None:
            log("info", f"{method.jni_name or hex(func.start)}: the return type {ret!r} could not be used ({exc}); "
                        "no prototype applied")
            return None
        raise
    summary.functions_typed += 1
    return _type_text(func) or str(type_obj)


def _tag(func, text: str, summary: ApplySummary) -> None:
    """Add the tag once; it is counted only when the function then has it (``add_tag`` adds nothing, silently,
    without the tag type)."""
    existing = {getattr(tag, "data", None) for tag in func.get_function_tags(tag_type=TAG_TYPE)}
    if text in existing:
        return
    func.add_tag(TAG_TYPE, text)
    if any(getattr(tag, "data", None) == text for tag in func.get_function_tags(tag_type=TAG_TYPE)):
        summary.tags += 1
    else:
        _error(summary, f"the '{TAG_TYPE}' tag could not be added to the function at {func.start:#x}")


#: Table entries applied between two cancellation checks (and progress reports).
ENTRY_STEP = 256


def _apply_tables(bv, nmap: NativeMap, options: ApplyOptions, state: State, summary: ApplySummary,
                  cancelled: Cancelled, progress: Progress = None) -> None:
    types = _Types(bv)
    ptrsize = view_arch(bv)[0]
    by_entry: Dict[int, List[NativeMethod]] = {}
    for method in nmap.methods:
        if method.entry is not None:
            by_entry.setdefault(method.entry, []).append(method)
    total = sum(len(table.entries) for table in nmap.tables)
    done = 0
    for index, table in enumerate(nmap.tables):
        if not index % 64:
            _check_cancel(cancelled)
        try:
            if options.type_tables and table.entries:
                base = types.get("JNINativeMethod")
                existing = bv.get_data_var_at(table.address)
                if base is None:
                    _error(summary, "the JNINativeMethod type is not available; tables are not typed")
                elif existing is not None and not getattr(existing, "auto_discovered", True) and \
                        state["tables"].get(table.address) != str(existing.type) and \
                        str(existing.type).split("[")[0] != str(base):
                    summary.tables_kept += 1
                else:
                    array_type = bn.Type.array(base, len(table.entries))
                    bv.define_user_data_var(table.address, array_type)
                    applied = bv.get_data_var_at(table.address)
                    state["tables"][table.address] = str(applied.type) if applied is not None else str(array_type)
                    summary.tables_typed += 1
            for entry in table.entries:
                done += 1
                if not done % ENTRY_STEP:
                    _check_cancel(cancelled)
                    if progress is not None:
                        progress(f"Applying ({done}/{total} table entries)")
                for offset, target in ((0, entry.name_ptr), (ptrsize, entry.sig_ptr), (2 * ptrsize, entry.function)):
                    bv.add_user_data_ref(entry.address + offset, target)
                    summary.data_refs += 1
                methods = by_entry.get(entry.address, [])
                if methods:
                    lines = [line for method in methods for line in entry_comment(method)]
                    _set_comment(bv, entry.address, lines, summary)
        except AnalysisCancelled:
            raise
        except Exception as exc:
            _error(summary, f"could not apply the table at {table.address:#x}: {exc}")


def _apply_functions(bv, nmap: NativeMap, options: ApplyOptions, state: State,
                     summary: ApplySummary, progress: Progress, cancelled: Cancelled) -> None:
    grouped = methods_by_function(nmap)
    if options.tag_functions and grouped:
        _tag_type(bv)
    for index, (address, methods) in enumerate(sorted(grouped.items())):
        if not index % 64:
            _check_cancel(cancelled)
            if progress is not None and index:
                progress(f"Applying ({index}/{len(grouped)} functions)")
        first = methods[0]
        if first.external:
            continue
        try:
            func = _function_for(bv, first, summary)
            if func is None:
                continue
            if options.name_functions and not first.shared and first.origin != "export" and first.jni_name:
                if _name_function(bv, func, first.jni_name, state["named"], summary):
                    state["named"][func.start] = first.jni_name
            if options.type_functions and first.prototype is not None:
                applied = _type_function(bv, func, first, state["typed"], summary)
                if applied is not None:
                    state["typed"][func.start] = applied
            _set_comment(func, func.start, function_comment(methods), summary)
            if options.tag_functions:
                text = "; ".join(f"{m.class_name or '?'}.{m.method}{m.signature or ''}" for m in methods[:8])
                _tag(func, text if len(methods) <= 8 else f"{text}; and {len(methods) - 8} more", summary)
        except AnalysisCancelled:
            raise
        except Exception as exc:
            _error(summary, f"could not apply the native function at {address:#x}: {exc}")


def _apply_sites(bv, nmap: NativeMap, summary: ApplySummary, cancelled: Cancelled) -> None:
    by_site: Dict[Tuple[int, int], List] = {}
    for reg in nmap.registrations:
        by_site.setdefault((reg.function, reg.site), []).append(reg)
    for index, ((function, site), regs) in enumerate(sorted(by_site.items())):
        if not index % 64:
            _check_cancel(cancelled)
        func = bv.get_function_at(function)
        if func is None:
            continue
        try:
            _set_comment(func, site, site_comment(regs), summary)
        except Exception as exc:
            _error(summary, f"could not comment the call at {site:#x}: {exc}")
    for index, item in enumerate(nmap.unresolved):
        if not index % 64:
            _check_cancel(cancelled)
        if item.weak:  # maybe not a registration at all: reported, not commented
            continue
        func = bv.get_function_at(item.function)
        if func is None:
            continue
        try:
            _set_comment(func, item.site, unresolved_comment(item), summary)
        except Exception as exc:
            _error(summary, f"could not comment the call at {item.site:#x}: {exc}")


def apply_map(bv, nmap: NativeMap, options: ApplyOptions, *, progress: Progress = None,
              cancelled: Cancelled = None) -> ApplySummary:
    """Name, type, comment and tag what ``nmap`` found, in one undo step.

    A function is named only over an analysis-default name (or a name this
    plugin gave it before and nobody changed since), and typed only when it
    has no user type (or the one this plugin set, unchanged).  Tables are
    handled the same way.  Cancelling reverts every change of the step.
    """
    summary = ApplySummary()
    state = load_state(bv)
    try:
        with _undo_group(bv) as undo:
            try:
                if options.type_functions or options.type_tables:
                    ensure_types(bv, summary)
                _apply_tables(bv, nmap, options, state, summary, cancelled, progress)
                _apply_functions(bv, nmap, options, state, summary, progress, cancelled)
                _apply_sites(bv, nmap, summary, cancelled)
                _check_cancel(cancelled)
            except AnalysisCancelled:
                summary.cancelled = True
                raise
    except AnalysisCancelled:
        summary.reverted = undo.reverted
        return summary
    try:
        _store_state(bv, state)
    except Exception as exc:
        log("debug", f"could not store the state: {exc}")
    return summary
