"""Plugin registration (commands, settings) and the command implementations.

Every command runs as a cancellable background task; only one task runs per
view at a time.  The changes of one command are a single undo step.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple

import binaryninja as bn

from . import bn_adapter as adapter
from .core.bind import build_map, instantiate
from .core.errors import AnalysisCancelled, ParseError
from .core.memory import MemoryImage
from .core.model import Arg, ConcreteCall, ConstArg, LoadArg, MethodTable, NativeMap, RelocSummary
from .core.report import markdown, plaintext
from .core.scan import ScanCache, find_registration_records, find_tables, parse_table_at

__all__ = ["COMMANDS", "MENU", "MapTask", "Options", "SETTINGS", "SETTINGS_GROUP", "TableHereTask", "register"]

MENU = "JNI Native Map"
SETTINGS_GROUP = "jni_natives"

#: Entries Map Table Here reads at most.
TABLE_HERE_ENTRIES = 4096

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("nameFunctions", {
        "title": "Name native functions",
        "type": "boolean",
        "default": True,
        "description": ("Give the functions that RegisterNatives binds their JNI specification names (the long name "
                        "when the method is overloaded). Only analysis-generated names are replaced, and a function "
                        "shared by several methods is not renamed."),
    }),
    ("typeFunctions", {
        "title": "Apply prototypes",
        "type": "boolean",
        "default": True,
        "description": ("Apply C prototypes built from the method signatures (JNIEnv*, jobject and the JNI types of "
                        "the parameters and the return value). Functions you typed yourself are kept."),
    }),
    ("typeTables", {
        "title": "Type method tables",
        "type": "boolean",
        "default": True,
        "description": "Type each method table as a JNINativeMethod array (data you typed yourself is kept).",
    }),
    ("tagFunctions", {
        "title": "Tag native functions",
        "type": "boolean",
        "default": True,
        "description": "Add a 'JNI Native' tag listing the Java methods to every native function.",
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after Map Native Methods.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
    ("maxScanMiB", {
        "title": "Data scan limit (MiB)",
        "type": "number",
        "default": 512,
        "minValue": 1,
        "maxValue": 4096,
        "description": ("Stop searching data sections for method tables after this many MiB. The view itself is read "
                        "up to 512 MiB (and at most four times the file size plus 1 MiB), so a larger value has no "
                        "further effect."),
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    name_functions: bool = True
    type_functions: bool = True
    type_tables: bool = True
    tag_functions: bool = True
    show_report: bool = True
    max_scan_mib: int = 512

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read(name: str, getter: str):
            try:
                if not settings.contains(_key(name)):
                    return _DEFAULTS[name]
                return getattr(settings, getter)(_key(name), bv)
            except Exception:  # API differences: fall back to the default
                return _DEFAULTS[name]

        try:
            mib = max(1, min(4096, int(read("maxScanMiB", "get_integer"))))
        except (TypeError, ValueError):
            mib = int(_DEFAULTS["maxScanMiB"])
        return cls(name_functions=bool(read("nameFunctions", "get_bool")),
                   type_functions=bool(read("typeFunctions", "get_bool")),
                   type_tables=bool(read("typeTables", "get_bool")),
                   tag_functions=bool(read("tagFunctions", "get_bool")),
                   show_report=bool(read("showReport", "get_bool")), max_scan_mib=mib)

    def apply_options(self) -> adapter.ApplyOptions:
        return adapter.ApplyOptions(self.name_functions, self.type_functions, self.type_tables, self.tag_functions)


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


# --------------------------------------------------------------------------- tasks


def _table_address(arg: Arg, image: MemoryImage) -> Optional[int]:
    """The table address a registration's methods argument names, when it is a constant or a readable slot."""
    if isinstance(arg, ConstArg):
        return arg.value
    if isinstance(arg, LoadArg):
        try:
            return image.ptr(arg.address)
        except ParseError:
            return None
    return None


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _launch(bv, make: Callable[[], "_Task"]) -> Optional["_Task"]:
    """Build the task with ``make`` and start it, unless a task already runs on ``bv``.

    The task is built only after the per-view guard is taken: a Binary Ninja
    background task shows in the status bar from the moment it is built, so
    building one that never starts would leave an entry behind.  A task whose
    start fails is finished here for the same reason.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    task: Optional[_Task] = None
    try:
        task = make()
        task.guard = key
        task.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        if task is not None:
            task.finish()
        raise
    return task


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.guard: Optional[object] = None
        self.completed = False
        self.cancelled_run = False
        #: notes of the limits that left data out in this run (the map's counts are then lower bounds)
        self.limit_notes: List[str] = []

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def _check(self) -> None:
        if self._cancelled():
            raise AnalysisCancelled("cancelled")

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            self.cancelled_run = True
            adapter.log("warn", "cancelled; nothing was changed")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _image(self) -> Tuple[MemoryImage, Optional[RelocSummary]]:
        self._progress("Reading the view")
        image = adapter.image_from_view(self.bv, cancelled=self._cancelled, progress=self._progress,
                                        notes=self.limit_notes)
        self._progress("Reading packed relocations")
        return adapter.relocation_overlay(self.bv, image, self._cancelled)

    def _symbols(self) -> adapter.ViewSymbols:
        self._progress("Reading symbols")
        return adapter.view_symbols(self.bv, adapter.load_state(self.bv)["named"], cancelled=self._cancelled,
                                    progress=self._progress)

    def _build(self, image: MemoryImage, tables, symbols: adapter.ViewSymbols, functions=None,
               records=(), notes: Tuple[str, ...] = (), cache: Optional[ScanCache] = None,
               keep: Optional[Callable[[ConcreteCall], bool]] = None, truncated: bool = False) -> NativeMap:
        cache = cache if cache is not None else ScanCache(image)
        calls, callers, unresolved = adapter.registration_calls(self.bv, tables, symbols, progress=self._progress,
                                                                cancelled=self._cancelled, functions=functions,
                                                                notes=self.limit_notes)
        concrete, more = instantiate(calls, callers)
        if keep is not None:
            concrete = tuple(call for call in concrete if keep(call))
        jlong = adapter.jlong_type(self.bv)
        extra: List[str] = list(self.limit_notes) + list(notes) + list(more)
        if jlong != "jlong":
            extra.append("the view's jlong is not 8 bytes wide, so int64_t is used for long (J) values")
        self._progress("Building the map")
        nmap = build_map(image, tables, concrete, unresolved, symbols.exports, records, image.ptrsize,
                         stdcall=adapter.is_pe_x86(self.bv), jlong_type=jlong, is_external=adapter.is_external(self.bv),
                         notes=extra, should_cancel=self._cancelled, cache=cache,
                         truncated=truncated or bool(self.limit_notes) or bool(more))
        late = [note for note in cache.notes if note not in nmap.notes]
        return dataclasses.replace(nmap, notes=nmap.notes + tuple(late), truncated=True) if late else nmap

    def _apply_and_report(self, nmap: NativeMap, relocs: Optional[RelocSummary], apply: bool, title: str,
                          report: bool) -> None:
        applied: List[Tuple[str, str]] = []
        if apply and nmap.methods:
            self._progress("Applying names, types and comments")
            summary = adapter.apply_map(self.bv, nmap, self.options.apply_options(), progress=self._progress,
                                        cancelled=self._cancelled)
            if summary.cancelled:
                raise AnalysisCancelled("cancelled")
            applied = summary.rows()
        named = sum(1 for m in nmap.methods if m.class_name is not None)
        bound = "at least " if nmap.truncated else ""  # a limit cut the run short (see the report notes)
        adapter.log("info", f"{_file_name(self.bv)}: {bound}{len(nmap.methods)} native methods ({named} with a "
                            f"class), {bound}{len(nmap.tables)} tables, {bound}{len(nmap.registrations)} "
                            f"registrations, {len(nmap.unresolved)} unresolved")
        if report:
            adapter.show_report(self.bv, title, markdown(nmap, relocs, applied, title),
                                plaintext(nmap, relocs, applied, title))
        elif not nmap.methods:
            _notify(f"No JNI native methods were found in {_file_name(self.bv)}; nothing was changed.")


class MapTask(_Task):
    """Map every native method of the view; ``apply`` False only reports."""

    def __init__(self, bv, apply: bool = True, options: Optional[Options] = None) -> None:
        super().__init__(bv, "mapping native methods")
        self.apply = apply
        self.options = options or Options.from_settings(bv)
        self.nmap: Optional[NativeMap] = None
        self.relocs: Optional[RelocSummary] = None

    def _run(self) -> None:
        image, self.relocs = self._image()
        cache = ScanCache(image)
        ranges = adapter.scan_ranges(self.bv)
        result = find_tables(image, ranges, max_bytes=self.options.max_scan_mib << 20,
                             should_cancel=self._cancelled, progress=self._progress, cache=cache)
        self._progress("Reading registration records")
        record_notes: List[str] = []
        # every entry may start a table of its own (a scanned run can hold several tables back to back), so a
        # [class name][table] record may point at any of them
        records = find_registration_records(image, ranges, [e.address for t in result.tables for e in t.entries],
                                            should_cancel=self._cancelled,
                                            max_bytes=self.options.max_scan_mib << 20, cache=cache,
                                            notes=record_notes)
        symbols = self._symbols()
        self.nmap = nmap = self._build(image, result.tables, symbols, records=records,
                                       notes=result.notes + tuple(record_notes), cache=cache,
                                       truncated=result.truncated or bool(cache.notes))
        title = f"{MENU}: {_file_name(self.bv)}"
        self._apply_and_report(nmap, self.relocs, self.apply, title, report=not self.apply or self.options.show_report)
        self.completed = True


class TableHereTask(_Task):
    """Read the method table at ``address`` (lenient names, at most 4096 entries) and apply it."""

    def __init__(self, bv, address: int, options: Optional[Options] = None) -> None:
        super().__init__(bv, "reading a method table")
        self.address = address
        self.options = options or Options.from_settings(bv)
        self.nmap: Optional[NativeMap] = None

    def _run(self) -> None:
        image, relocs = self._image()
        cache = ScanCache(image)
        try:
            table = parse_table_at(image, self.address, None, lenient=True, max_entries=TABLE_HERE_ENTRIES,
                                   origin="cursor", cache=cache)
        except ParseError as exc:
            _notify(f"No JNINativeMethod table at {self.address:#x}: {exc}", level="warn")
            return
        capped = len(table.entries) >= TABLE_HERE_ENTRIES
        if capped:
            # the valid run may go on past the cap: say so rather than read the cap as the table's length
            text = (f"the table at {self.address:#x} has at least {len(table.entries)} valid entries; read up to "
                    f"the {TABLE_HERE_ENTRIES}-entry limit")
            adapter.log("warn", text)
            self.limit_notes.append(text)
        tables: Tuple[MethodTable, ...] = (table,)
        symbols = self._symbols()
        referencing = set()
        for count, ref in enumerate(self.bv.get_code_refs(table.address, 3 * image.ptrsize * len(table.entries))):
            if not count % 1024:
                self._check()
            start = getattr(getattr(ref, "function", None), "start", None)
            if isinstance(start, int):
                referencing.add(start)
        # the code that references the table and what it calls (a registerNativeMethods-style helper)
        functions = adapter.candidate_functions(self.bv, tables, adapter.ViewSymbols(), cancelled=self._cancelled,
                                                notes=self.limit_notes)
        entries = frozenset(entry.address for entry in table.entries)

        def keep(call: ConcreteCall) -> bool:
            """Registrations of this table, and the unresolved calls in the code that references it."""
            address = _table_address(call.methods, image)
            return address in entries if address is not None else call.function in referencing

        nmap = self.nmap = self._build(image, tables, adapter.ViewSymbols([], [], symbols.wrappers),
                                       functions=functions, cache=cache, keep=keep, truncated=capped)
        title = f"{MENU}: table at {self.address:#x} in {_file_name(self.bv)}"
        self._apply_and_report(nmap, relocs, True, title, report=True)
        self.completed = True


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def map_native_methods(bv) -> Optional[MapTask]:
    """Command: map and apply."""
    return _launch(bv, lambda: MapTask(bv, True))  # type: ignore[return-value]


def show_report_command(bv) -> Optional[MapTask]:
    """Command: map and report without changing the view."""
    return _launch(bv, lambda: MapTask(bv, False))  # type: ignore[return-value]


def map_table_here(bv, address: int) -> Optional[TableHereTask]:
    """Command: read the table at the current address."""
    if bv is None or not isinstance(address, int):
        raise ValueError("Map Table Here needs a view and an address")
    return _launch(bv, lambda: TableHereTask(bv, address))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


def _has_address(bv, address) -> bool:
    return bv is not None and isinstance(address, int)


COMMANDS = (
    ("register", "Map Native Methods",
     "Map Java native methods to their functions; name, type, comment and tag them", map_native_methods, _has_view),
    ("register", "Show Report (No Changes)", "Report the Java native methods without changing the view",
     show_report_command, _has_view),
    ("register_for_address", "Map Table Here", "Read the JNINativeMethod table that starts at this address",
     map_table_here, _has_address),
)


def register() -> None:
    """Register the settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
