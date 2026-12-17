"""Offline stand-in for the parts of the Binary Ninja Python API this plugin uses (tests only).

Signatures and enumeration values follow the real API
(``tests/test_api_conformance.py`` compares them with Binary Ninja 6.0's
Python sources when an installation is found), so a wrong argument list
fails here as it would in the product.  Module-level lists record what the
plugin did; ``reset()`` clears every piece of shared state between tests.

The views model what the plugin reads and writes: segments, sections, a
parent (raw) view, the image base, symbols, data variables and data
references, comments, tags, user types (``parse_types_from_string`` and
``parse_type_string`` have a small C parser for typedefs, structs, arrays
and prototypes), functions with Medium Level IL in normal and SSA form,
parameter values at call sites, platforms with an associated Thumb
platform, code references, metadata and undo transactions.
"""

from __future__ import annotations

import enum
import json
import re
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# --------------------------------------------------------------------------- enums (values as in enums.py)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


class RegisterValueType(enum.IntEnum):
    UndeterminedValue = 0
    EntryValue = 1
    ConstantValue = 2
    ConstantPointerValue = 3
    ExternalPointerValue = 4
    StackFrameOffset = 5
    ReturnAddressValue = 6
    ImportedAddressValue = 7


class MediumLevelILOperation(enum.IntEnum):
    MLIL_NOP = 0
    MLIL_SET_VAR = 1
    MLIL_LOAD = 6
    MLIL_LOAD_STRUCT = 7
    MLIL_VAR = 10
    MLIL_ADDRESS_OF = 13
    MLIL_CONST = 17
    MLIL_CONST_PTR = 19
    MLIL_EXTERN_PTR = 20
    MLIL_IMPORT = 22
    MLIL_ADD = 23
    MLIL_SX = 50
    MLIL_ZX = 51
    MLIL_LOW_PART = 52
    MLIL_CALL = 56
    MLIL_CALL_UNTYPED = 57
    MLIL_RET = 64
    MLIL_TAILCALL = 83
    MLIL_TAILCALL_UNTYPED = 84
    MLIL_SET_VAR_SSA = 114
    MLIL_VAR_SSA = 119
    MLIL_VAR_ALIASED = 121
    MLIL_CALL_SSA = 126
    MLIL_CALL_UNTYPED_SSA = 127
    MLIL_TAILCALL_SSA = 130
    MLIL_TAILCALL_UNTYPED_SSA = 131
    MLIL_LOAD_SSA = 139
    MLIL_LOAD_STRUCT_SSA = 140
    MLIL_VAR_PHI = 146


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False}
TASKS: List[Any] = []  # every BackgroundTask built (a real one begins in the core when it is constructed)


def queue_response(function: str, value: Any) -> None:
    """Test helper: script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def reset() -> None:
    """Test helper: forget everything the previous test did."""
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    TASKS.clear()
    STATE["ui"] = False
    PluginCommand.reset()
    Settings.reset()
    BackgroundTaskThread.cancel_after = None


# --------------------------------------------------------------------------- logging


def log_debug(text: Any, logger: str = "") -> None:
    LOG.append(("debug", str(text), logger))


def log_info(text: Any, logger: str = "") -> None:
    LOG.append(("info", str(text), logger))


def log_warn(text: Any, logger: str = "") -> None:
    LOG.append(("warn", str(text), logger))


def log_error(text: Any, logger: str = "") -> None:
    LOG.append(("error", str(text), logger))


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}
    fail_register = False

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}
        cls.fail_register = False

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if type(self).fail_register:
            return False
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (None if resource is None else id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        self._values[(key, None if resource is None else id(resource))] = bool(value)
        return True

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        self._values[(key, None if resource is None else id(resource))] = value
        return True


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    """Like the real one, a task exists (in the status bar) from construction until ``finish()``; every task
    built is recorded in ``TASKS`` so tests can check none is left unfinished."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]
        TASKS.append(self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    cancel_after: Optional[int] = None  # test hook: report cancelled after this many progress updates

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def __getattribute__(self, name: str) -> Any:
        if name == "cancelled":
            limit = type(self).cancel_after
            if limit is not None and len(object.__getattribute__(self, "progress_history")) > limit:
                return True
        return object.__getattribute__(self, name)

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    return _answer("show_message_box", (title, text), MessageBoxButtonResult.OKButton)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


# --------------------------------------------------------------------------- architectures and platforms


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    def __init__(self, name: str, arch: Optional[Architecture] = None,
                 thumb: Optional["Platform"] = None) -> None:
        self._name = name
        self._arch = arch
        self._thumb = thumb

    @property
    def name(self) -> str:
        return self._name

    @property
    def arch(self) -> Optional[Architecture]:
        return self._arch

    def get_associated_platform_by_address(self, addr):
        """ARM: an odd address selects the Thumb platform and drops the bit (as in Binary Ninja)."""
        if self._thumb is not None and addr & 1:
            return self._thumb, addr & ~1
        return self, addr

    def __repr__(self) -> str:
        return f"<platform: {self._name}>"


# --------------------------------------------------------------------------- types


class QualifiedName:
    """Just enough of ``types.QualifiedName``: hashable, compares equal to its string form."""

    def __init__(self, name: Any = None) -> None:
        if isinstance(name, QualifiedName):
            self.name = list(name.name)
        elif isinstance(name, (list, tuple)):
            self.name = [str(n) for n in name]
        else:
            self.name = [] if name is None else [str(name)]

    def __str__(self) -> str:
        return "::".join(self.name)

    def __repr__(self) -> str:
        return repr(str(self))

    def __hash__(self) -> int:
        return hash(str(self))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QualifiedName):
            return self.name == other.name
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented


class Type:
    """A parsed type: ``kind`` is struct/typedef/function/pointer/array/primitive/named; ``width`` its size."""

    def __init__(self, kind: str, width: int, text: str = "", members: Sequence[Tuple[int, str, str]] = (),
                 target: str = "", alignment: int = 1, convention: str = "") -> None:
        self.kind = kind
        self._width = width
        self.text = text
        self.members = list(members)  # (offset or index, name, type text)
        self.target = target
        self.alignment = alignment
        self.convention = convention

    @property
    def width(self) -> int:
        return self._width

    @staticmethod
    def array(type: "Type", count: int) -> "Type":
        if not isinstance(type, Type) or not isinstance(count, int) or count < 0:
            raise TypeError("Type.array needs a Type and a count")
        return Type("array", type.width * count, f"{type.text}[{count:#x}]", target=type.text,
                    alignment=type.alignment)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"


class BasicTypeParserResult:
    def __init__(self, types: Dict[QualifiedName, Type], variables: Dict[QualifiedName, Type],
                 functions: Dict[QualifiedName, Type]) -> None:
        self.types = types
        self.variables = variables
        self.functions = functions


# --------------------------------------------------------------------------- symbols


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        if isinstance(sym_type, str):
            sym_type = SymbolType[sym_type]
        self._type = SymbolType(sym_type)
        self._address = addr
        self._short_name = short_name
        self._full_name = full_name if full_name is not None else short_name
        self._raw_name = raw_name if raw_name is not None else self._full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self._auto = auto

    @property
    def type(self) -> SymbolType:
        return self._type

    @property
    def address(self) -> int:
        return self._address

    @property
    def name(self) -> str:
        return self._full_name

    @property
    def short_name(self) -> str:
        return self._short_name

    @property
    def full_name(self) -> str:
        return self._full_name

    @property
    def raw_name(self) -> str:
        return self._raw_name

    @property
    def auto(self) -> bool:
        return self._auto

    def __repr__(self) -> str:
        return f"<{self._type.name}: {self.name!r} @ {self._address:#x}{' (auto)' if self._auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


def auto_symbol(sym_type: SymbolType, addr: int, name: str, raw_name: Optional[str] = None) -> CoreSymbol:
    """Test helper: a symbol as analysis or a loader would create it."""
    return CoreSymbol(sym_type, addr, name, raw_name=raw_name, auto=True)


# --------------------------------------------------------------------------- view pieces


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable,
                 data_length: Optional[int] = None) -> None:
        self._start = start
        self._length = length
        self._data_length = length if data_length is None else data_length
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def data_length(self) -> int:
        return self._data_length

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self._name = name
        self._start = start
        self._length = length
        self._semantics = semantics

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def semantics(self) -> SectionSemantics:
        return self._semantics


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self._filename = filename
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def filename(self) -> str:
        return self._filename

    @property
    def session_id(self) -> int:
        return self._session_id


class DataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = False) -> None:
        self._address = address
        self._type = type_obj
        self._auto_discovered = auto_discovered

    @property
    def address(self) -> int:
        return self._address

    @property
    def type(self) -> Type:
        return self._type

    @property
    def auto_discovered(self) -> bool:
        return self._auto_discovered


class ReferenceSource:
    def __init__(self, function: Optional["Function"], arch: Optional[Architecture], address: int) -> None:
        self.function = function
        self.arch = arch
        self.address = address


class RegisterValue:
    def __init__(self, value: int = 0, offset: int = 0,
                 type: RegisterValueType = RegisterValueType.UndeterminedValue, confidence: int = 255,
                 size: int = 0) -> None:
        self.value = value
        self.offset = offset
        self.type = type
        self.confidence = confidence
        self.size = size


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self._name = name
        self._icon = icon

    @property
    def name(self) -> str:
        return self._name

    @property
    def icon(self) -> str:
        return self._icon


class Tag:
    def __init__(self, tag_type: TagType, data: str) -> None:
        self._type = tag_type
        self.data = data

    @property
    def type(self) -> TagType:
        return self._type


# --------------------------------------------------------------------------- Medium Level IL


class Variable:
    """A function variable; equal when function and name match."""

    def __init__(self, func: Any, name: str) -> None:
        self._function = func
        self._name = name

    @property
    def function(self) -> Any:
        return self._function

    @property
    def name(self) -> str:
        return self._name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Variable) and (self._function, self._name) == (other._function, other._name)

    def __hash__(self) -> int:
        return hash((id(self._function), self._name))

    def __repr__(self) -> str:
        return f"<var {self._name}>"


class SSAVariable:
    def __init__(self, var: Variable, version: int) -> None:
        self.var = var
        self.version = version

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SSAVariable) and (self.var, self.version) == (other.var, other.version)

    def __hash__(self) -> int:
        return hash((self.var, self.version))

    def __repr__(self) -> str:
        return f"<ssa {self.var.name}#{self.version}>"


class MediumLevelILInstruction:
    """An MLIL expression: an operation, named operands (also attributes) and an address.

    ``ssa_form`` is the SSA expression linked by the test builder (the
    expression itself when none was linked); ``value`` is the dataflow value
    (undetermined unless set).  ``broken`` makes the operation unreadable,
    like an expression the core cannot describe.
    """

    def __init__(self, operation: MediumLevelILOperation, address: int = 0, **operands: Any) -> None:
        self._operation = MediumLevelILOperation(operation)
        self._address = address
        self._operands = dict(operands)
        self._ssa: Optional["MediumLevelILInstruction"] = None
        self._value = RegisterValue()
        self.broken = False

    @property
    def operation(self) -> MediumLevelILOperation:
        if self.broken:
            raise RuntimeError("the core rejected this expression")
        return self._operation

    @property
    def address(self) -> int:
        return self._address

    @property
    def ssa_form(self) -> "MediumLevelILInstruction":
        return self._ssa if self._ssa is not None else self

    @property
    def value(self) -> RegisterValue:
        return self._value

    @property
    def detailed_operands(self) -> List[Tuple[str, Any, str]]:
        return [(name, value, type(value).__name__) for name, value in self._operands.items()]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        operands = self.__dict__.get("_operands", {})
        if name in operands:
            return operands[name]
        raise AttributeError(name)

    def __repr__(self) -> str:
        return f"<{self._operation.name} @ {self._address:#x}>"


class MediumLevelILFunction:
    def __init__(self, source_function: "Function", instructions: Sequence[MediumLevelILInstruction] = (),
                 ssa: Optional["MediumLevelILFunction"] = None) -> None:
        self._source = source_function
        self._instructions = list(instructions)
        self._ssa = ssa
        self.definitions: Dict[SSAVariable, MediumLevelILInstruction] = {}

    @property
    def source_function(self) -> "Function":
        return self._source

    @property
    def instructions(self) -> Iterator[MediumLevelILInstruction]:
        yield from self._instructions

    @property
    def ssa_form(self) -> Optional["MediumLevelILFunction"]:
        return self._ssa

    def get_ssa_var_definition(self, ssa_var: Any) -> Optional[MediumLevelILInstruction]:
        if isinstance(ssa_var, MediumLevelILInstruction):
            ssa_var = ssa_var.src
        if not isinstance(ssa_var, SSAVariable):
            raise ValueError("Expected SSAVariable")
        return self.definitions.get(ssa_var)


# --------------------------------------------------------------------------- functions


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Optional[Platform] = None) -> None:
        self._view = view
        self._start = start
        self._platform = platform
        self.comments: Dict[int, str] = {}
        self.user_type: Optional[Type] = None
        self.auto_type: Optional[Type] = None
        self.params: List[Variable] = []
        self.parameters: Dict[Tuple[int, int], RegisterValue] = {}  # (call site, index) -> value
        self.mlil_function: Optional[MediumLevelILFunction] = None
        self.mlil_error: Optional[BaseException] = None
        self.callees: List[int] = []
        self.tags: List[Tag] = []
        self.thunk = False

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def arch(self) -> Optional[Architecture]:
        return self._platform.arch if self._platform is not None else self._view.arch

    @property
    def symbol(self) -> CoreSymbol:
        found = self._view.get_symbol_at(self._start)
        return found if found is not None else auto_symbol(SymbolType.FunctionSymbol, self._start,
                                                           f"sub_{self._start:x}")

    @property
    def name(self) -> str:
        return self.symbol.name

    @property
    def is_thunk(self) -> bool:
        return self.thunk

    @property
    def has_user_type(self) -> bool:
        return self.user_type is not None

    @property
    def type(self) -> Optional[Type]:
        return self.user_type or self.auto_type

    @property
    def return_type(self) -> Optional[Type]:
        current = self.type
        if current is None or current.kind != "function":
            return None
        return Type("named", 0, current.target, target=current.target)

    @property
    def parameter_vars(self) -> List[Variable]:
        return list(self.params)

    @property
    def mlil(self) -> Optional[MediumLevelILFunction]:
        if self.mlil_error is not None:
            raise self.mlil_error
        return self.mlil_function

    @property
    def callee_addresses(self) -> List[int]:
        return list(self.callees)

    def get_parameter_at(self, addr: int, func_type: Optional[Type], i: int,
                         arch: Optional[Architecture] = None) -> RegisterValue:
        return self.parameters.get((addr, i), RegisterValue())

    def set_user_type(self, value: Any) -> None:
        if isinstance(value, str):
            value, _ = self._view.parse_type_string(value)
        if not isinstance(value, Type) or value.kind != "function":
            raise TypeError("a function type is needed")
        self.user_type = value
        self._view.mutations.append(("function_type", self._start))

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._view.mutations.append(("function_comment", addr))
        self.comments[addr] = comment

    def add_tag(self, tag_type: str, data: str, addr: Optional[int] = None, auto: bool = False,
                arch: Optional[Architecture] = None) -> None:
        found = self._view.get_tag_type(tag_type)
        if found is None:
            return  # as in Binary Ninja: no tag type, no tag, no error
        self.tags.append(Tag(found, data))
        self._view.mutations.append(("tag", self._start))

    def get_function_tags(self, auto: Optional[bool] = None, tag_type: Optional[str] = None) -> List[Tag]:
        return [tag for tag in self.tags if tag_type is None or tag.type.name == tag_type]

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


# --------------------------------------------------------------------------- the view


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` the plugin uses."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, segments: Optional[Sequence[Segment]] = None,
                 sections: Optional[Sequence[Section]] = None, view_type: str = "ELF",
                 filename: str = "sample.so", parent_view: Optional["BinaryView"] = None,
                 image_base: Optional[int] = None, original_image_base: Optional[int] = None) -> None:
        self._data = bytearray(data)
        self._start = start
        self._arch = arch if arch is not None else Architecture()
        self._platform = platform
        self._view_type = view_type
        self._file = FileMetadata(filename)
        self._parent_view = parent_view
        self._image_base = start if image_base is None else image_base
        self._original_image_base = self._image_base if original_image_base is None else original_image_base
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self._sections = {s.name: s for s in (sections or [])}
        self.comments: Dict[int, str] = {}
        self._functions: Dict[int, Function] = {}
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, List[CoreSymbol]] = {}
        self._metadata: Dict[str, Any] = {}
        self.user_types: Dict[QualifiedName, Type] = {}
        self.data_vars: Dict[int, DataVariable] = {}
        self.data_refs: List[Tuple[int, int]] = []
        self.tag_types_defined: Dict[str, TagType] = {}
        self.undo_groups = 0
        self.mutations: List[tuple] = []
        self.parsed_sources: List[str] = []
        self.code_refs: List[Tuple[int, int, Optional[int]]] = []  # (source, target, function start)
        self.reverted = 0
        self._session: Dict[str, Any] = {}
        self._snapshots: List[tuple] = []
        self.fail_parse: Optional[str] = None
        self.views: Dict[str, "BinaryView"] = {}

    # -- state snapshots for revert
    def _snapshot(self) -> tuple:
        return (dict(self._user_symbols), dict(self.comments), dict(self._functions),
                {a: (dict(f.comments), f.user_type, list(f.tags)) for a, f in self._functions.items()},
                dict(self.user_types), dict(self.data_vars), dict(self._metadata), list(self.data_refs),
                dict(self.tag_types_defined))

    def _restore(self, snap: tuple) -> None:
        (self._user_symbols, self.comments, self._functions, functions, self.user_types, self.data_vars,
         self._metadata, self.data_refs, self.tag_types_defined) = snap
        for addr, func in self._functions.items():
            comments, user_type, tags = functions.get(addr, ({}, None, []))
            func.comments, func.user_type, func.tags = dict(comments), user_type, list(tags)
        self.reverted += 1

    # -- identity and geometry
    @property
    def file(self) -> FileMetadata:
        return self._file

    @property
    def view_type(self) -> str:
        return self._view_type

    @property
    def arch(self) -> Optional[Architecture]:
        return self._arch

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def parent_view(self) -> Optional["BinaryView"]:
        return self._parent_view

    def get_view_of_type(self, name: str) -> Optional["BinaryView"]:
        return self.views.get(name)

    @property
    def image_base(self) -> int:
        return self._image_base

    @property
    def original_image_base(self) -> int:
        return self._original_image_base

    @property
    def session_data(self) -> Dict[str, Any]:
        return self._session

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def address_size(self) -> int:
        return self._arch.address_size if self._arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self._arch.endianness if self._arch is not None else Endianness.LittleEndian

    def read(self, addr: int, length: int) -> bytes:
        lo = max(addr, self._start) - self._start
        hi = min(addr + length, self.end) - self._start
        return bytes(self._data[lo:hi]) if hi > lo and addr >= self._start else b""

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        return next((s for s in self._segments if s.start <= addr < s.end), None)

    # -- references
    def add_code_ref(self, source: int, target: int, function: Optional[int] = None) -> None:
        """Test helper (not part of the real API): an instruction at ``source`` references ``target``."""
        self.code_refs.append((source, target, function))

    def get_code_refs(self, addr: int, length: Optional[int] = None,
                      max_items: Optional[int] = None) -> Iterator[ReferenceSource]:
        end = addr + (length or 1)
        for source, target, function in self.code_refs:
            if addr <= target < end:
                func = self._functions.get(function) if function is not None else None
                yield ReferenceSource(func, self._arch, source)

    def add_user_data_ref(self, from_addr: int, to_addr: int) -> None:
        self.data_refs.append((from_addr, to_addr))
        self.mutations.append(("data_ref", from_addr))

    # -- functions
    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def add_fake_function(self, start: int, platform: Optional[Platform] = None) -> Function:
        """Test helper (not part of the real API): a function found by analysis."""
        func = Function(self, start, platform or self._platform)
        self._functions[start] = func
        return func

    def get_function_at(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        return self._functions.get(addr)

    def create_user_function(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        if plat is None:
            if self._platform is None:
                raise Exception("Attempting to call create_user_function with no specified platform")
            plat = self._platform
        if not self._start <= addr < self.end or addr in self._functions:
            return self._functions.get(addr)
        func = Function(self, addr, plat)
        self._functions[addr] = func
        self.mutations.append(("function", addr))
        return func

    # -- symbols
    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        """Test helper: a symbol a loader created (``auto``)."""
        sym._auto = True
        self._auto_symbols.setdefault(sym.address, []).append(sym)

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        if addr in self._user_symbols:
            return self._user_symbols[addr]
        found = self._auto_symbols.get(addr)
        return found[0] if found else None

    def _all_symbols(self) -> List[CoreSymbol]:
        out = list(self._user_symbols.values())
        for symbols in self._auto_symbols.values():
            out.extend(s for s in symbols if s.address not in self._user_symbols)
        return sorted(out, key=lambda s: s.address)

    def get_symbols_of_type(self, sym_type: SymbolType, start: Optional[int] = None, length: Optional[int] = None,
                            namespace: Any = None) -> List[CoreSymbol]:
        if isinstance(sym_type, str):
            sym_type = SymbolType[sym_type]
        out = [s for s in self._all_symbols() if s.type == sym_type]
        if start is not None:
            out = [s for s in out if start <= s.address < start + (length or 1)]
        return out

    def get_symbols_by_name(self, name: str, namespace: Any = None,
                            ordered_filter: Optional[List[SymbolType]] = None) -> List[CoreSymbol]:
        return [s for s in self._all_symbols() if name in (s.name, s.raw_name, s.short_name)]

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    # -- comments
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.mutations.append(("comment", addr))
        self.comments[addr] = comment

    # -- tags
    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self.tag_types_defined.get(name)

    def create_tag_type(self, name: str, icon: str) -> TagType:
        tag_type = TagType(name, icon)
        self.tag_types_defined[name] = tag_type
        self.mutations.append(("tag_type", name))
        return tag_type

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    @contextmanager
    def undoable_transaction(self):
        self.undo_groups += 1
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self._snapshots.append(self._snapshot())
        return f"undo-{len(self._snapshots)}"

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- types
    def parse_types_from_string(self, text: str, options: Optional[List[str]] = None,
                                include_dirs: Optional[List[str]] = None,
                                import_dependencies: bool = True) -> BasicTypeParserResult:
        if not isinstance(text, str):
            raise ValueError("Source must be a string")
        if self.fail_parse is not None and self.fail_parse in text:
            raise SyntaxError("the type parser rejected the source")
        self.parsed_sources.append(text)
        types = _CParser(self).parse(text)
        return BasicTypeParserResult({QualifiedName(n): t for n, t in types.items()}, {}, {})

    def parse_type_string(self, text: str, import_dependencies: bool = True) -> Tuple[Type, QualifiedName]:
        if self.fail_parse is not None and self.fail_parse in text:
            raise SyntaxError("the type parser rejected the declaration")
        return _CParser(self).declaration(text)

    def define_user_type(self, name: Any, type_obj: Any) -> None:
        if not isinstance(type_obj, Type):
            raise TypeError("define_user_type needs a Type")
        self.user_types[QualifiedName(name)] = type_obj
        self.mutations.append(("type", str(QualifiedName(name))))

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        return self.user_types.get(QualifiedName(name))

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if not isinstance(var_type, Type):
            raise TypeError("define_user_data_var needs a Type here")
        self.data_vars[addr] = DataVariable(addr, var_type, False)
        self.mutations.append(("data_var", addr))
        return self.data_vars[addr]

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self.data_vars.get(addr)

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


FakeBinaryView = BinaryView


# --------------------------------------------------------------------------- C declaration parser (fake)

_PRIMITIVES = {"int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2, "int32_t": 4, "uint32_t": 4,
               "int64_t": 8, "uint64_t": 8, "bool": 1, "float": 4, "double": 8, "char": 1, "void": 0,
               "int": 4, "long": -1, "size_t": -1}
_TOKEN = re.compile(r"\s*(?:([A-Za-z_][A-Za-z0-9_]*)|(0x[0-9a-fA-F]+|\d+)|(\.\.\.|[{};*\[\](),:=])|(\S))")
_CONVENTIONS = {"__cdecl", "__stdcall"}


class _CParser:
    """Enough C for the plugin's declarations: typedefs, structs, pointers, arrays and prototypes."""

    def __init__(self, view: BinaryView) -> None:
        self.view = view
        self.ptr = view.address_size
        self.defined: Dict[str, Type] = {}
        self.pos = 0
        self.toks: List[str] = []

    def tokenize(self, text: str) -> None:
        out = []
        pos = 0
        while pos < len(text):
            match = _TOKEN.match(text, pos)
            if match is None:
                break
            pos = match.end()
            if match.group(4):
                raise SyntaxError(f"unexpected character {match.group(4)!r}")
            out.append(next(g for g in match.groups() if g))
        self.toks = out
        self.pos = 0

    def peek(self) -> str:
        return self.toks[self.pos] if self.pos < len(self.toks) else ""

    def take(self, expected: Optional[str] = None) -> str:
        if self.pos >= len(self.toks):
            raise SyntaxError("unexpected end of input")
        token = self.toks[self.pos]
        if expected is not None and token != expected:
            raise SyntaxError(f"expected {expected!r}, got {token!r}")
        self.pos += 1
        return token

    def lookup(self, name: str) -> Optional[Type]:
        return self.defined.get(name) or self.view.user_types.get(QualifiedName(name))

    def base(self) -> Type:
        while self.peek() in ("const", "volatile", "unsigned", "signed"):
            self.take()
        token = self.take()
        if token == "struct":
            name = self.take()
            found = self.lookup(name)
            return found if found is not None else Type("incomplete", 0, f"struct {name}", target=name)
        if token in _PRIMITIVES:
            width = _PRIMITIVES[token]
            width = self.ptr if width < 0 else width
            while self.peek() in ("const", "volatile"):
                self.take()
            return Type("primitive", width, token, alignment=max(1, width))
        found = self.lookup(token)
        if found is None:
            raise SyntaxError(f"unknown type name {token!r}")
        return Type(found.kind, found.width, token, found.members, found.target, found.alignment)

    def pointers(self, base: Type) -> Type:
        result = base
        while self.peek() in ("*", "const", "volatile"):
            if self.take() == "*":
                result = Type("pointer", self.ptr, f"{result.text}*", target=result.text, alignment=self.ptr)
        return result

    def params(self) -> List[Tuple[Type, str]]:
        self.take("(")
        out: List[Tuple[Type, str]] = []
        if self.peek() == ")":
            self.take()
            return out
        while True:
            ptype = self.pointers(self.base())
            name = self.take() if self.peek() not in (",", ")") else ""
            if ptype.kind == "incomplete":
                raise SyntaxError(f"parameter has incomplete type {ptype.text}")
            if ptype.text == "void" and name:
                raise SyntaxError("parameter of type void")
            out.append((ptype, name))
            if self.take() == ")":
                return out

    def declaration(self, text: str) -> Tuple[Type, QualifiedName]:
        """``type`` or ``ret [convention] name(params)``."""
        self.tokenize(text.strip().rstrip(";"))
        result = self.pointers(self.base())
        convention = ""
        while self.peek() in _CONVENTIONS:
            convention = self.take()
        name = ""
        if self.peek() and self.peek() != "(":
            name = self.take()
        if self.peek() == "(":
            params = self.params()
            text_params = ", ".join(f"{t.text} {n}".strip() for t, n in params)
            result = Type("function", 0, f"{result.text} {convention + ' ' if convention else ''}({text_params})",
                          target=result.text, members=[(i, n, t.text) for i, (t, n) in enumerate(params)],
                          convention=convention)
        if self.pos != len(self.toks):
            raise SyntaxError(f"unexpected {self.peek()!r}")
        if result.kind == "incomplete":
            raise SyntaxError(f"incomplete type {result.text}")
        return result, QualifiedName(name)

    def parse(self, text: str) -> Dict[str, Type]:
        self.tokenize(text)
        while self.pos < len(self.toks):
            token = self.take()
            if token == "struct":
                self.struct()
            elif token == "typedef":
                self.typedef()
            else:
                raise SyntaxError(f"unexpected token {token!r}")
        return dict(self.defined)

    def typedef(self) -> None:
        target = self.pointers(self.base())
        name = self.take()
        self.take(";")
        self.defined[name] = Type("typedef", target.width, name, target=target.text, alignment=target.alignment)

    def struct(self) -> None:
        name = self.take()
        if self.peek() == ";":
            self.take()
            return
        self.take("{")
        members = []
        offset = 0
        align = 1
        while self.peek() != "}":
            field_type = self.pointers(self.base())
            member = self.take()
            count = 1
            while self.peek() == "[":
                self.take()
                count *= int(self.take(), 0)
                self.take("]")
            self.take(";")
            if field_type.kind == "incomplete" or field_type.width == 0:
                raise SyntaxError(f"field {member} has incomplete type {field_type.text}")
            field_align = field_type.alignment
            offset = (offset + field_align - 1) // field_align * field_align
            members.append((offset, member, field_type.text))
            offset += field_type.width * count
            align = max(align, field_align)
        self.take("}")
        self.take(";")
        offset = (offset + align - 1) // align * align
        self.defined[name] = Type("struct", offset, name, members, alignment=align)
