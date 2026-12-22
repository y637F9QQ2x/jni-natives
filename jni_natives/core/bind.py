"""Pairing registration calls with tables and classes, and building the native method map.

The adapter turns the IL of each registration call into symbolic arguments
(:mod:`.model` ``Arg`` values).  A call inside a helper such as
``registerNativeMethods(env, className, methods, n)`` refers to the helper's
parameters; :func:`instantiate` replaces them with the arguments of each
caller (class and table from the same caller stay together), at most two
caller levels up.  :func:`build_map` then reads the class names and tables
and decides names, prototypes, overloads and shared functions.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .errors import AnalysisCancelled, ParseError
from .jni import ENV_REGISTER_VIA, mangle, parse_method_descriptor, prototype
from .memory import MemoryImage
from .model import (Arg, CallerArgs, ConcreteCall, ConstArg, ExportName, FindClassArg, LoadArg, MethodDescriptor,
                    MethodEntry, MethodTable, NativeMap, NativeMethod, ParamArg, Prototype, RegisterCall, Registration,
                    RegistrationRecord, UnknownArg, Unresolved, has_param)
from .scan import ScanCache, parse_table_at

__all__ = ["MAX_CALLERS", "MAX_CONFLICTS", "MAX_INSTANCES", "MAX_REGISTERED_ENTRIES", "build_map", "instantiate",
           "parse_signature", "resolve_class", "resolve_table", "substitute"]

#: Callers of one helper that are followed.
MAX_CALLERS = 64
#: Concrete calls one run may produce (a guard against call graphs that fan out).
MAX_INSTANCES = 100_000
#: Largest count a call may give for a table that the scan did not find.
MAX_CALL_ENTRIES = 4096
#: ``FindClassArg`` nesting that is still unwrapped.
MAX_ARG_DEPTH = 64
#: Table entries all registrations of one run may name together.
MAX_REGISTERED_ENTRIES = 200_000
#: Conflicts one map lists.
MAX_CONFLICTS = 20_000
#: Registered methods named in the conflict of one export.
CONFLICT_EXAMPLES = 3
#: Exports, and functions, handled between two cancellation checks.
CANCEL_EXPORTS = 1024
CANCEL_FUNCTIONS = 1024

Cancel = Optional[Callable[[], bool]]


def _unwrap(arg: Arg) -> Tuple[int, Arg]:
    """``(number of FindClassArg layers, innermost argument)`` (iterative; capped)."""
    layers = 0
    while isinstance(arg, FindClassArg) and layers < MAX_ARG_DEPTH:
        arg = arg.name
        layers += 1
    if isinstance(arg, FindClassArg):
        return layers, UnknownArg("class expression nested too deeply")
    return layers, arg


def _wrap(layers: int, arg: Arg) -> Arg:
    for _ in range(layers):
        arg = FindClassArg(arg)
    return arg


def substitute(arg: Arg, args: Sequence[Arg]) -> Arg:
    """``arg`` with its parameter replaced by the caller's argument."""
    layers, inner = _unwrap(arg)
    if isinstance(inner, ParamArg):
        if 0 <= inner.index < len(args):
            inner = args[inner.index]
        else:
            inner = UnknownArg(f"the caller passes no argument {inner.index}")
    return _wrap(layers, inner)


def _no_param(arg: Arg, reason: str) -> Arg:
    layers, inner = _unwrap(arg)
    if isinstance(inner, ParamArg):
        inner = UnknownArg(reason)
    return _wrap(layers, inner)


def instantiate(calls: Sequence[RegisterCall], callers_by_function: Mapping[int, Sequence[CallerArgs]],
                max_depth: int = 2, max_callers: int = MAX_CALLERS
                ) -> Tuple[Tuple[ConcreteCall, ...], Tuple[str, ...]]:
    """Concrete calls: parameters replaced by each caller's arguments, ``max_depth`` caller levels up.

    Each caller gives one concrete call, so the class and the table a caller
    passes stay paired.  At most ``max_callers`` callers per function are
    followed; parameters that stay unresolved become :class:`UnknownArg`.
    """
    out: List[ConcreteCall] = []
    notes: List[str] = []
    for call in calls:
        work: List[Tuple[Arg, Arg, Arg, int, Tuple[int, ...], int]] = [
            (call.clazz, call.methods, call.count, call.function, (), 0)]
        while work:
            if len(out) >= MAX_INSTANCES:
                notes.append(f"stopped after {MAX_INSTANCES} instantiated calls")
                return tuple(out), tuple(notes)
            clazz, methods, count, function, chain, depth = work.pop()
            if not (has_param(clazz) or has_param(methods) or has_param(count)):
                out.append(ConcreteCall(call.site, call.function, call.via_kind, clazz, methods, count,
                                        call.class_is_string, chain))
                continue
            callers = list(callers_by_function.get(function, ()))[:max_callers] if depth < max_depth else []
            if not callers:
                if depth >= max_depth:
                    reason = f"a parameter of the function at {function:#x}, followed {max_depth} callers up"
                else:
                    reason = f"a parameter of the function at {function:#x}, which has no known callers"
                out.append(ConcreteCall(call.site, call.function, call.via_kind, _no_param(clazz, reason),
                                        _no_param(methods, reason), _no_param(count, reason), call.class_is_string,
                                        chain))
                continue
            for caller in reversed(callers):
                work.append((substitute(clazz, caller.args), substitute(methods, caller.args),
                             substitute(count, caller.args), caller.function, chain + (caller.site,), depth + 1))
    return tuple(out), tuple(notes)


def _string_from(arg: Arg, image: MemoryImage, cache: ScanCache) -> Tuple[Optional[str], str]:
    if isinstance(arg, ConstArg):
        name = cache.class_name(arg.value)
        return (name, f"string at {arg.value:#x}") if name else (None, f"no class name string at {arg.value:#x}")
    if isinstance(arg, LoadArg):
        try:
            pointer = image.ptr(arg.address)
        except ParseError:
            return None, f"the class name pointer at {arg.address:#x} is not readable"
        name = cache.class_name(pointer)
        if name:
            return name, f"string pointer at {arg.address:#x}"
        return None, f"no class name string at {pointer:#x} (loaded from {arg.address:#x})"
    if isinstance(arg, UnknownArg):
        return None, arg.reason
    if isinstance(arg, ParamArg):
        return None, f"argument {arg.index} of the caller"
    return None, "not a constant class name"


def resolve_class(arg: Arg, image: MemoryImage, class_is_string: bool = False,
                  cache: Optional[ScanCache] = None) -> Tuple[Optional[str], str]:
    """``(class name or None, where it came from / why it is unknown)``."""
    cache = cache if cache is not None else ScanCache(image)
    if class_is_string:
        return _string_from(arg, image, cache)
    layers, inner = _unwrap(arg)
    if layers == 1:
        name, source = _string_from(inner, image, cache)
        return name, f"FindClass({source})" if name else source
    if layers > 1:
        return None, "FindClass of a class value"
    if isinstance(inner, ConstArg):
        return None, "a constant jclass value"
    if isinstance(inner, LoadArg):
        return None, f"a jclass loaded from {inner.address:#x}"
    if isinstance(inner, ParamArg):
        return None, f"jclass argument {inner.index} of the caller"
    if isinstance(inner, UnknownArg):
        return None, inner.reason
    return None, "unknown class"


def _count(arg: Arg) -> Tuple[Optional[int], str]:
    if isinstance(arg, ConstArg):
        value = arg.value & 0xFFFFFFFF
        if value >= 0x80000000 or value == 0:
            return None, f"count {arg.value:#x} is not positive"
        return value, ""
    if isinstance(arg, UnknownArg):
        return None, f"count unknown ({arg.reason})"
    return None, "count is not a constant"


def _parse(image: MemoryImage, address: int, count: Optional[int], cache: ScanCache,
           memo: Dict[Tuple[int, Optional[int]], object]) -> MethodTable:
    """:func:`.scan.parse_table_at` once per ``(address, count)`` of a run (errors included)."""
    key = (address, count)
    if key not in memo:
        try:
            memo[key] = parse_table_at(image, address, count, max_entries=MAX_CALL_ENTRIES, origin="call",
                                       cache=cache)
        except ParseError as exc:
            memo[key] = (exc.message, exc.offset)
    found = memo[key]
    if isinstance(found, MethodTable):
        return found
    message, offset = found  # type: ignore[misc]
    raise ParseError(message, offset)


def resolve_table(call: ConcreteCall, entry_index: Mapping[int, Tuple[MethodTable, int]],
                  image: MemoryImage, cache: Optional[ScanCache] = None,
                  memo: Optional[Dict[Tuple[int, Optional[int]], object]] = None
                  ) -> Tuple[Optional[MethodTable], str]:
    """The entries ``call`` registers and a note on the count, or ``None`` and the reason.

    A table pointer that is an entry of a scanned table selects the entries
    from there; the count clips them (an unknown count uses the scanned
    length).  Otherwise the call's count of entries is parsed strictly.
    ``cache`` and ``memo`` (kept for one run) make a table that many calls
    name cost one parse.
    """
    cache = cache if cache is not None else ScanCache(image)
    memo = memo if memo is not None else {}
    methods = call.methods
    if isinstance(methods, ConstArg):
        address = methods.value
    elif isinstance(methods, LoadArg):
        try:
            address = image.ptr(methods.address)
        except ParseError:
            return None, f"the table pointer at {methods.address:#x} is not readable"
    elif isinstance(methods, UnknownArg):
        return None, f"table unknown ({methods.reason})"
    else:
        return None, "table is not a constant"
    count, count_note = _count(call.count)
    found = entry_index.get(address)
    if found is not None:
        table, position = found
        entries = table.entries[position:]
        if count is None:
            return MethodTable(address, entries, table.origin), f"{count_note}; used the {len(entries)} scanned entries"
        note = f"count {count} clipped to the {len(entries)} entries found" if count > len(entries) else ""
        return MethodTable(address, entries[:count], table.origin), note
    try:
        if count is not None and count <= MAX_CALL_ENTRIES:
            return _parse(image, address, count, cache, memo), ""
        table = _parse(image, address, None, cache, memo)
    except ParseError as exc:
        return None, f"no method table at {address:#x} ({exc.message})"
    if len(table.entries) >= MAX_CALL_ENTRIES:
        # the valid run may go on past the cap: say so rather than read the cap as the table's length
        read = f"at least {len(table.entries)} valid entries; read up to the {MAX_CALL_ENTRIES}-entry limit"
        if count is not None:
            return MethodTable(address, table.entries[:count], "call"), f"count {count} clipped to {read}"
        return table, f"{count_note}; {read}"
    if count is not None:
        return MethodTable(address, table.entries[:count], "call"), f"count {count} clipped to {len(table.entries)}"
    return table, f"{count_note}; used the {len(table.entries)} valid entries found"


def _entry_index(tables: Iterable[MethodTable]) -> Dict[int, Tuple[MethodTable, int]]:
    index: Dict[int, Tuple[MethodTable, int]] = {}
    for table in tables:
        for position, entry in enumerate(table.entries):
            index.setdefault(entry.address, (table, position))
    return index


def _record_count(image: MemoryImage, record: RegistrationRecord) -> Optional[int]:
    """The ``jint`` count of a ``{className, methods, count}`` record, or ``None`` when the slot after the table
    pointer does not hold one.

    The count is the 32-bit integer at the start of that slot, in the
    image's byte order; on a 64-bit image the other half of the slot (the
    struct's padding) must be zero, and a slot the relocation overlay
    supplies holds a pointer, not a count.
    """
    size = image.ptrsize
    addr = record.address + 2 * size
    try:
        raw = image.read(addr, size)
    except ParseError:
        return None
    if image.overlay is not None and image.overlay.covers(addr):
        return None
    if any(raw[4:]):
        return None
    value = int.from_bytes(raw[:4], "big" if image.big_endian else "little", signed=True)
    return value if value > 0 else None


def _entry_hints(table: MethodTable, hints: Mapping[int, str], counts: Mapping[int, Optional[int]]
                 ) -> List[Optional[str]]:
    """The class a data record gives each entry of ``table``.

    A record's class applies from the entry it points at up to the next
    entry that has a record of its own (a scanned run may hold several
    tables back to back), or for exactly its count of entries when the
    record carries a count that fits in the rest of the run.
    """
    out: List[Optional[str]] = []
    hint: Optional[str] = None
    left = 0
    total = len(table.entries)
    for position, entry in enumerate(table.entries):
        own = hints.get(entry.address)
        if own is not None:
            hint = own
            count = counts.get(entry.address)
            left = count if count is not None and count <= total - position else total - position
        elif left <= 0:
            hint = None
        out.append(hint)
        left -= 1
    return out


@dataclass(frozen=True)
class _Found:
    """A table entry with the class it was registered for."""

    class_name: Optional[str]
    source: str
    entry: MethodEntry
    site: Optional[int]
    origin: str


def parse_signature(text: str) -> Optional[MethodDescriptor]:
    """The descriptor of ``text``, or ``None`` when it is not one."""
    try:
        return parse_method_descriptor(text)
    except ParseError:
        return None


def _registered(image: MemoryImage, calls: Sequence[ConcreteCall], index: Mapping[int, Tuple[MethodTable, int]],
                hints: Mapping[int, str], lost: List[Unresolved], extra: Dict[int, MethodTable], cache: ScanCache,
                notes: List[str], should_cancel: Cancel) -> Tuple[List[Registration], List[_Found]]:
    registrations: List[Registration] = []
    found: List[_Found] = []
    seen: Set[Tuple] = set()
    memo: Dict[Tuple[int, Optional[int]], object] = {}
    total = 0
    for call in calls:
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled")
        table, note = resolve_table(call, index, image, cache, memo)
        if table is None:
            # a call through slot 215 of a table whose table argument is not even a constant may be any virtual
            # call: it is listed, but no comment is written at it
            weak = call.via_kind == ENV_REGISTER_VIA and not isinstance(call.methods, (ConstArg, LoadArg))
            lost.append(Unresolved(call.site, call.function, note, call.chain, weak))
            continue
        class_name, source = resolve_class(call.clazz, image, call.class_is_string, cache)
        if class_name is None and table.address in hints:
            class_name, source = hints[table.address], f"inferred from a data record ({source})"
        key = (call.site, call.chain, table.address, len(table.entries), class_name)
        if key in seen:
            continue
        if total + len(table.entries) > MAX_REGISTERED_ENTRIES:
            notes.append(f"registrations were read up to {MAX_REGISTERED_ENTRIES} table entries; the remaining "
                         "calls were not used")
            break
        total += len(table.entries)
        seen.add(key)
        if table.address not in index:
            extra.setdefault(table.address, table)
        registrations.append(Registration(call.site, call.function, call.via_kind, class_name, source, table.address,
                                          len(table.entries), call.chain, note))
        found.extend(_Found(class_name, source, entry, call.site, "call") for entry in table.entries)
    return registrations, found


def build_map(image: MemoryImage, tables: Sequence[MethodTable], concrete_calls: Sequence[ConcreteCall] = (),
              unresolved: Sequence[Unresolved] = (), exports: Sequence[ExportName] = (),
              records: Sequence[RegistrationRecord] = (), ptrsize: int = 8, stdcall: bool = False,
              jlong_type: str = "jlong", is_external: Optional[Callable[[int], bool]] = None,
              notes: Sequence[str] = (), should_cancel: Cancel = None, cache: Optional[ScanCache] = None,
              truncated: bool = False) -> NativeMap:
    """The native method map: every method of every table and export, with its class, name and prototype.

    Overloaded methods (same class and name, different parameters) get JNI
    long names.  A function used by several methods is marked ``shared``
    and keeps a prototype only when all their signatures agree; the others
    are listed as conflicts, and so are exports that differ from a
    registration of the same method (one conflict per export, at most
    :data:`MAX_CONFLICTS`).  ``is_external`` marks functions that are imports
    or stubs.  A data record (``records``) names the class of the entries
    from the one it points at up to the next entry with a record of its own,
    or for its count of entries when it has one.  ``should_cancel`` is
    polled once per registration call and every 1024 exports and functions;
    ``cache`` is the run's :class:`.scan.ScanCache`.  ``truncated`` says a
    limit cut the inputs short (the map's counts are then lower bounds); the
    registration entry limit sets it too.
    """
    cache = cache if cache is not None else ScanCache(image)
    out_notes: List[str] = list(notes)
    notes_before = len(out_notes)
    tables = list(tables)
    index = _entry_index(tables)
    hints: Dict[int, str] = {}
    counts: Dict[int, Optional[int]] = {}
    for record in records:
        if record.table not in hints:
            hints[record.table] = record.class_name
            counts[record.table] = _record_count(image, record)
    lost: List[Unresolved] = list(unresolved)
    extra: Dict[int, MethodTable] = {}
    registrations, found = _registered(image, concrete_calls, index, hints, lost, extra, cache, out_notes,
                                       should_cancel)
    truncated = truncated or len(out_notes) > notes_before  # the registration entry limit was reached
    registered = {item.entry.address for item in found}
    for table in tables:
        for entry, hint in zip(table.entries, _entry_hints(table, hints, counts)):
            if entry.address not in registered:
                found.append(_Found(hint, "inferred from a data record" if hint else "no registration found", entry,
                                    None, "record" if hint else "scan"))
    known = {item.entry.address for item in found if item.class_name is not None}
    unique: Dict[Tuple[int, Optional[str]], _Found] = {}
    for item in found:
        if item.class_name is None and item.entry.address in known:
            continue
        unique.setdefault((item.entry.address, item.class_name), item)
    params_by_name: Dict[Tuple[str, str], Set[str]] = {}
    for item in unique.values():
        if item.class_name is not None:
            params_by_name.setdefault((item.class_name, item.entry.name), set()).add(item.entry.descriptor.args)
    for export in exports:
        if export.arg_descriptor is not None:
            params_by_name.setdefault((export.class_name, export.method), set()).add(export.arg_descriptor)
    protos = _Prototypes(stdcall, jlong_type)
    methods: List[NativeMethod] = []
    for item in unique.values():
        entry = item.entry
        desc = entry.descriptor
        jni_name = None
        if item.class_name is not None:
            overloaded = len(params_by_name.get((item.class_name, entry.name), ())) > 1
            jni_name = mangle(item.class_name, entry.name, desc.args if overloaded else None)
        methods.append(NativeMethod(item.class_name, entry.name, entry.signature, entry.function, entry.thumb,
                                    item.origin, entry.address, item.site, jni_name, protos.get(desc),
                                    class_source=item.source, fast=desc.fast))
    conflicts = _Conflicts()
    methods.extend(_export_methods(exports, methods, conflicts, protos, should_cancel))
    by_function: Dict[int, List[NativeMethod]] = {}
    for method in methods:
        by_function.setdefault(method.function, []).append(method)
    final: List[NativeMethod] = []
    for number, function in enumerate(sorted(by_function)):
        if should_cancel is not None and not number % CANCEL_FUNCTIONS and should_cancel():
            raise AnalysisCancelled("cancelled")
        group = by_function[function]
        shared = len({(m.class_name, m.method, m.signature) for m in group}) > 1
        agree = len({(m.prototype.ret, m.prototype.params) for m in group if m.prototype is not None}) <= 1
        if shared and not agree:
            conflicts.add(function, tuple(sorted(f"{m.class_name or '?'}.{m.method}{m.signature or ''}"
                                                 for m in group)))
        external = bool(is_external(function)) if is_external is not None else False
        for method in sorted(group, key=lambda m: (m.class_name or "", m.method, m.signature or "", m.entry or 0)):
            final.append(replace(method, prototype=method.prototype if agree else None, shared=shared,
                                 external=external))
    if conflicts.dropped:
        out_notes.append(f"only the first {MAX_CONFLICTS} conflicts are listed ({conflicts.dropped} more)")
    all_tables = tuple(sorted(tables + list(extra.values()), key=lambda t: t.address))
    return NativeMap(tuple(final), all_tables, tuple(registrations), tuple(lost), tuple(exports),
                     tuple(conflicts.items), tuple(out_notes), truncated)


class _Prototypes:
    """One :class:`Prototype` per descriptor and run (methods with the same signature share it)."""

    def __init__(self, stdcall: bool, jlong_type: str) -> None:
        self.stdcall = stdcall
        self.jlong_type = jlong_type
        self._made: Dict[Tuple[MethodDescriptor, bool], Prototype] = {}

    def get(self, desc: MethodDescriptor, keep_return: bool = False) -> Prototype:
        key = (desc, keep_return)
        if key not in self._made:
            self._made[key] = prototype(desc, self.stdcall, self.jlong_type, keep_return=keep_return)
        return self._made[key]


class _Conflicts:
    """At most :data:`MAX_CONFLICTS` conflicts; the rest are only counted."""

    def __init__(self) -> None:
        self.items: List[Tuple[int, Tuple[str, ...]]] = []
        self.dropped = 0

    def add(self, function: int, texts: Tuple[str, ...]) -> None:
        if len(self.items) < MAX_CONFLICTS:
            self.items.append((function, texts))
        else:
            self.dropped += 1


def _export_methods(exports: Sequence[ExportName], methods: Sequence[NativeMethod], conflicts: _Conflicts,
                    protos: _Prototypes, should_cancel: Cancel = None) -> List[NativeMethod]:
    """Methods for the ``Java_`` exports that no table entry already maps to the same function.

    An export that matches one registered method takes its signature (a full
    prototype); a long name without a match gives the parameter types and
    keeps the function's return type; a short name without a match is only
    listed.  Exports with the same class, method, parameters and address
    (the ``_0xxxx`` escape spells one name many ways) count once, and an
    export whose registered methods use other functions is one conflict
    that names the first few of them.
    """
    # one pass over the methods: by (class, method) for short names, by (class, method, parameters) for long
    # names, so each export is one lookup (a long name matches a method whose descriptor has exactly its
    # parameters; both descriptors are valid, so this is the same as comparing the "(<args>)" prefixes)
    by_key: Dict[Tuple[str, str], List[NativeMethod]] = {}
    by_args: Dict[Tuple[str, str, str], List[NativeMethod]] = {}
    parsed: Dict[str, Optional[MethodDescriptor]] = {}
    for method in methods:
        if method.class_name is not None:
            by_key.setdefault((method.class_name, method.method), []).append(method)
            signature = method.signature or ""
            if signature not in parsed:
                parsed[signature] = parse_signature(signature)
            desc = parsed[signature]
            if desc is not None:
                by_args.setdefault((method.class_name, method.method, desc.args), []).append(method)
    matched: Dict[Tuple[str, str, Optional[str]], Tuple[List[NativeMethod], frozenset]] = {}
    seen: Set[Tuple[str, str, Optional[str], int]] = set()
    out: List[NativeMethod] = []
    for number, export in enumerate(exports):
        if should_cancel is not None and not number % CANCEL_EXPORTS and should_cancel():
            raise AnalysisCancelled("cancelled")
        key = (export.class_name, export.method, export.arg_descriptor)
        if key + (export.address,) in seen:
            continue
        seen.add(key + (export.address,))
        if key not in matched:
            if export.arg_descriptor is None:
                found = by_key.get((export.class_name, export.method), [])
            else:
                found = by_args.get((export.class_name, export.method, export.arg_descriptor), [])
            matched[key] = (found, frozenset(m.function for m in found))
        matches, functions = matched[key]
        if export.address in functions:
            continue
        if matches:
            shown = "; ".join(f"{m.class_name}.{m.method}{m.signature} is registered to {m.function:#x}"
                              for m in matches[:CONFLICT_EXAMPLES])
            more = f" (and {len(matches) - CONFLICT_EXAMPLES} more)" if len(matches) > CONFLICT_EXAMPLES else ""
            conflicts.add(export.address, (f"{export.symbol} is exported at {export.address:#x}, but {shown}{more}",))
        signature = matches[0].signature if len(matches) == 1 else None
        desc = parse_signature(signature) if signature is not None else None
        proto: Optional[Prototype] = None
        if desc is not None:
            proto = protos.get(desc)
        elif export.arg_descriptor is not None:
            args = parse_signature(f"({export.arg_descriptor})V")
            if args is not None:
                proto = protos.get(args, keep_return=True)
        out.append(NativeMethod(export.class_name, export.method, signature, export.address, False, "export", None,
                                None, export.symbol, proto, class_source="export name"))
    return out
