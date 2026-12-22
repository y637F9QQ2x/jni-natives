"""Immutable result types shared by the core modules.

Everything here is a frozen dataclass: the parsers build them once and the
adapter, the report and the tests only read them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

__all__ = [
    "Arg", "CallerArgs", "ConcreteCall", "ConstArg", "ExportName", "FindClassArg", "LoadArg", "MethodDescriptor",
    "MethodEntry", "MethodTable", "NativeMap", "NativeMethod", "ParamArg", "Prototype", "Region", "RegisterCall",
    "Registration", "RegistrationRecord", "Reloc", "RelocSource", "RelocSummary", "ScanResult", "Unresolved",
    "arg_text", "has_param",
]


# --------------------------------------------------------------------------- memory and relocations


@dataclass(frozen=True, slots=True)
class Region:
    """``data`` mapped at ``start`` with its permissions (``name`` is informational)."""

    start: int
    data: bytes
    name: str = ""
    readable: bool = True
    writable: bool = False
    executable: bool = False

    @property
    def end(self) -> int:
        return self.start + len(self.data)

    def __contains__(self, addr: object) -> bool:
        return isinstance(addr, int) and self.start <= addr < self.end


@dataclass(frozen=True, slots=True)
class Reloc:
    """One decoded relocation: link-time ``offset``, type, symbol index and addend (0 for REL forms)."""

    offset: int
    rtype: int
    sym: int
    addend: int


@dataclass(frozen=True, slots=True)
class RelocSource:
    """What one relocation source contributed.

    ``kind`` names the source (``APS2 RELA``, ``Android RELR``, ...);
    ``applied_by_view`` is True when sampling showed the view already holds
    the relocated values; ``overlaid`` is the number of slots the overlay
    supplies; ``skipped`` counts relocations that were not usable.
    """

    kind: str
    count: int
    applied_by_view: bool
    overlaid: int
    skipped: int
    note: str = ""


@dataclass(frozen=True, slots=True)
class RelocSummary:
    sources: Tuple[RelocSource, ...] = ()
    delta: int = 0
    notes: Tuple[str, ...] = ()

    @property
    def overlaid(self) -> int:
        return sum(source.overlaid for source in self.sources)


# --------------------------------------------------------------------------- descriptors and tables


@dataclass(frozen=True, slots=True)
class MethodDescriptor:
    """A parsed JVM method descriptor: parameter field descriptors and return descriptor.

    ``fast`` is True for the legacy ``!`` prefix (fast native) that ART
    still accepts.
    """

    params: Tuple[str, ...]
    ret: str
    fast: bool = False

    @property
    def args(self) -> str:
        """The parameter part without parentheses (what a JNI long name encodes)."""
        return "".join(self.params)

    @property
    def text(self) -> str:
        return f"{'!' if self.fast else ''}({self.args}){self.ret}"


@dataclass(frozen=True, slots=True)
class MethodEntry:
    """One ``JNINativeMethod {name, signature, fnPtr}`` record at ``address``.

    ``function`` is the code address (the Thumb bit cleared); ``thumb`` is
    True when ``fnPtr`` had it set.
    """

    address: int
    name: str
    signature: str
    descriptor: MethodDescriptor
    function: int
    thumb: bool
    name_ptr: int
    sig_ptr: int

    @property
    def fn_ptr(self) -> int:
        return self.function | 1 if self.thumb else self.function


@dataclass(frozen=True, slots=True)
class MethodTable:
    """A run of method entries at ``address`` (``origin``: ``scan``, ``call`` or ``cursor``)."""

    address: int
    entries: Tuple[MethodEntry, ...]
    origin: str = "scan"

    @property
    def stride(self) -> int:
        if len(self.entries) > 1:
            return self.entries[1].address - self.entries[0].address
        return 0

    @property
    def end(self) -> int:
        if not self.entries:
            return self.address
        last = self.entries[-1].address
        step = self.stride or 0
        return last + step if step else last + 1


@dataclass(frozen=True, slots=True)
class ScanResult:
    tables: Tuple[MethodTable, ...]
    scanned: int
    truncated: bool
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RegistrationRecord:
    """A data record ``[className ptr][table ptr]`` (an inferred class hint)."""

    address: int
    class_name: str
    table: int


# --------------------------------------------------------------------------- symbolic call arguments


@dataclass(frozen=True, slots=True)
class ConstArg:
    """A constant (an address or a number)."""

    value: int


@dataclass(frozen=True, slots=True)
class LoadArg:
    """The pointer-sized value stored at ``address`` (a data slot)."""

    address: int


@dataclass(frozen=True, slots=True)
class ParamArg:
    """The ``index``-th parameter of the function the call is in."""

    index: int


@dataclass(frozen=True, slots=True)
class FindClassArg:
    """The class ``FindClass(name)`` returns."""

    name: "Arg"


@dataclass(frozen=True, slots=True)
class UnknownArg:
    reason: str


Arg = Union[ConstArg, LoadArg, ParamArg, FindClassArg, UnknownArg]


def has_param(arg: Arg) -> bool:
    """``arg`` depends on a parameter of its function (iteratively, so a deep tree cannot recurse)."""
    stack = [arg]
    seen = 0
    while stack and seen < 4096:
        seen += 1
        item = stack.pop()
        if isinstance(item, ParamArg):
            return True
        if isinstance(item, FindClassArg):
            stack.append(item.name)
    return False


def arg_text(arg: Arg) -> str:
    """A short description of ``arg`` for reports."""
    parts = []
    item: object = arg
    depth = 0
    while isinstance(item, FindClassArg) and depth < 16:
        parts.append("FindClass(")
        item = item.name
        depth += 1
    if isinstance(item, ConstArg):
        inner = f"{item.value:#x}"
    elif isinstance(item, LoadArg):
        inner = f"[{item.address:#x}]"
    elif isinstance(item, ParamArg):
        inner = f"arg{item.index}"
    elif isinstance(item, UnknownArg):
        inner = f"unknown ({item.reason})"
    else:
        inner = "?"
    return "".join(parts) + inner + ")" * len(parts)


# --------------------------------------------------------------------------- calls


@dataclass(frozen=True, slots=True)
class RegisterCall:
    """A registration call found in the IL of ``function`` at ``site``.

    ``via_kind`` says how the call was recognized (``env slot``, a wrapper
    name, ...).  ``clazz`` is a ``jclass`` value, or a class-name string
    when ``class_is_string`` (``jniRegisterNativeMethods`` and
    ``AndroidRuntime::registerNativeMethods`` take the name).
    """

    site: int
    function: int
    via_kind: str
    clazz: Arg
    methods: Arg
    count: Arg
    class_is_string: bool = False


@dataclass(frozen=True, slots=True)
class CallerArgs:
    """A call at ``site`` in ``function`` to a helper, with its arguments."""

    site: int
    function: int
    args: Tuple[Arg, ...]


@dataclass(frozen=True, slots=True)
class ConcreteCall:
    """A registration call with the helper parameters replaced by a caller's arguments.

    ``chain`` lists the helper call sites that were followed, innermost first.
    """

    site: int
    function: int
    via_kind: str
    clazz: Arg
    methods: Arg
    count: Arg
    class_is_string: bool = False
    chain: Tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Unresolved:
    """A registration call that could not be resolved, and why.

    ``weak`` marks a call that may not be a registration at all (a call
    through slot 215 of a function table whose table argument is not a
    constant, as a C++ virtual call looks): it is reported but not commented.
    """

    site: int
    function: int
    reason: str
    chain: Tuple[int, ...] = ()
    weak: bool = False


@dataclass(frozen=True, slots=True)
class Registration:
    """A resolved registration: which class got which entries of which table."""

    site: int
    function: int
    via_kind: str
    class_name: Optional[str]
    class_source: str
    table: int
    count: int
    chain: Tuple[int, ...] = ()
    note: str = ""


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class ExportName:
    """A decoded ``Java_`` export (``arg_descriptor`` is set for long names)."""

    symbol: str
    address: int
    class_name: str
    method: str
    arg_descriptor: Optional[str] = None


@dataclass(frozen=True, slots=True)
class Prototype:
    """A C prototype: return type (``""``: keep the function's own), ``(type, name)`` parameters."""

    ret: str
    params: Tuple[Tuple[str, str], ...]
    stdcall: bool = False

    def render(self, name: str, ret: Optional[str] = None) -> str:
        """``ret [__stdcall ]name(type name, ...)``; ``ret`` overrides an empty return type."""
        result = ret if ret else self.ret
        if not result:
            raise ValueError("the prototype keeps the function's return type: pass ret")
        params = ", ".join(f"{ctype} {pname}" for ctype, pname in self.params)
        convention = "__stdcall " if self.stdcall else ""
        return f"{result} {convention}{name}({params})"


@dataclass(frozen=True, slots=True)
class NativeMethod:
    """One Java native method and the function that implements it.

    ``origin`` is ``call`` (a resolved registration), ``scan`` (a table no
    resolved call names), ``record`` (a table with a data-record class
    hint) or ``export`` (a ``Java_`` export).  ``class_name`` is ``None``
    when unknown.  ``jni_name`` is the JNI specification name (long when the
    method is overloaded), ``None`` without a class.  ``shared`` is True when
    other methods use the same function.
    """

    class_name: Optional[str]
    method: str
    signature: Optional[str]
    function: int
    thumb: bool
    origin: str
    entry: Optional[int]
    site: Optional[int]
    jni_name: Optional[str]
    prototype: Optional[Prototype]
    shared: bool = False
    class_source: str = ""
    external: bool = False
    fast: bool = False


@dataclass(frozen=True, slots=True)
class NativeMap:
    methods: Tuple[NativeMethod, ...] = ()
    tables: Tuple[MethodTable, ...] = ()
    registrations: Tuple[Registration, ...] = ()
    unresolved: Tuple[Unresolved, ...] = ()
    exports: Tuple[ExportName, ...] = ()
    conflicts: Tuple[Tuple[int, Tuple[str, ...]], ...] = ()
    notes: Tuple[str, ...] = field(default_factory=tuple)
    #: A limit cut the search or the registrations short: the counts are lower bounds (the notes say which).
    truncated: bool = False

    @property
    def functions(self) -> Tuple[int, ...]:
        return tuple(sorted({method.function for method in self.methods}))
