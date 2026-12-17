"""What the Java Native Interface and the JVM specifications fix: names, descriptors, types, slots.

Everything here is written from the public specifications:

* the JVM Specification for unqualified names (4.2.2), field and method
  descriptors (4.3.2, 4.3.3) and modified UTF-8 (4.4.7);
* the JNI Specification for native method names ("Resolving Native Method
  Names": short and long names and the ``_1``, ``_2``, ``_3``, ``_0xxxx``
  escapes), the C types of Java types and the indexes of the ``JNIEnv``
  function table.

The tables are immutable (tuples, frozensets and mapping proxies).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, List, Optional, Sequence, Tuple

from .errors import LimitError, ParseError
from .model import ExportName, MethodDescriptor, Prototype

__all__ = [
    "ENV_REGISTER_VIA", "ENV_SLOTS", "FALLBACK_TYPES", "MAX_DESCRIPTOR", "MAX_NAME", "TYPE_NAMES", "WRAPPERS", "WrapperSpec",
    "c_type", "decode_export", "decode_mutf8", "fallback_source", "is_class_name", "is_method_name", "mangle",
    "parse_method_descriptor", "prototype", "slot_offset", "wrapper_role",
]

#: Longest descriptor, name or string the parsers accept (bytes or characters).
MAX_DESCRIPTOR = 4096
MAX_NAME = 1024
MAX_SLOTS = 255
MAX_DIMENSIONS = 255

PRIMITIVES = MappingProxyType({"Z": "jboolean", "B": "jbyte", "C": "jchar", "S": "jshort", "I": "jint",
                               "J": "jlong", "F": "jfloat", "D": "jdouble"})
ARRAY_TYPES = MappingProxyType({"Z": "jbooleanArray", "B": "jbyteArray", "C": "jcharArray", "S": "jshortArray",
                                "I": "jintArray", "J": "jlongArray", "F": "jfloatArray", "D": "jdoubleArray"})
SPECIAL_CLASSES = MappingProxyType({"java/lang/String": "jstring", "java/lang/Class": "jclass",
                                    "java/lang/Throwable": "jthrowable"})

#: Indexes in the JNIEnv function table (JNI Specification, "Interface Function Table").
ENV_SLOTS = MappingProxyType({"FindClass": 6, "NewGlobalRef": 21, "NewLocalRef": 25, "GetObjectClass": 31,
                              "RegisterNatives": 215})
#: How a registration through the JNIEnv function table is labelled.
ENV_REGISTER_VIA = "RegisterNatives (JNIEnv slot 215)"

_NAME_FORBIDDEN = frozenset(".;[/")
_METHOD_FORBIDDEN = frozenset(".;[/<>")
_ALNUM = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_HEX = frozenset("0123456789abcdefABCDEF")


def slot_offset(name: str, ptrsize: int) -> int:
    """The byte offset of the JNIEnv function ``name`` in the function table."""
    if ptrsize not in (4, 8):
        raise ValueError(f"unsupported pointer size {ptrsize!r}")
    return ENV_SLOTS[name] * ptrsize


# --------------------------------------------------------------------------- modified UTF-8


def decode_mutf8(raw: bytes, limit: int = MAX_DESCRIPTOR) -> str:
    """Decode modified UTF-8 (``C0 80`` for U+0000, supplementary characters as surrogate pairs).

    Four-byte forms, overlong forms (other than ``C0 80``), a raw NUL,
    truncated sequences and unpaired surrogates raise :class:`ParseError`.
    """
    if len(raw) > limit:
        raise LimitError(f"string longer than {limit} bytes", 0)
    units: List[int] = []
    index = 0
    size = len(raw)
    while index < size:
        byte = raw[index]
        if byte < 0x80:
            if byte == 0:
                raise ParseError("NUL byte inside a modified UTF-8 string", index)
            units.append(byte)
            index += 1
            continue
        if byte & 0xE0 == 0xC0:
            width = 2
        elif byte & 0xF0 == 0xE0:
            width = 3
        else:
            raise ParseError(f"invalid modified UTF-8 lead byte {byte:#04x}", index)
        if index + width > size:
            raise ParseError("truncated modified UTF-8 sequence", index)
        value = byte & (0x1F if width == 2 else 0x0F)
        for follow in raw[index + 1:index + width]:
            if follow & 0xC0 != 0x80:
                raise ParseError("invalid modified UTF-8 continuation byte", index)
            value = value << 6 | follow & 0x3F
        if (width == 2 and value < 0x80 and value != 0) or (width == 3 and value < 0x800):
            raise ParseError("overlong modified UTF-8 sequence", index)
        units.append(value)
        index += width
    return _from_utf16(units)


def _from_utf16(units: Sequence[int]) -> str:
    out: List[str] = []
    index = 0
    while index < len(units):
        unit = units[index]
        if 0xD800 <= unit <= 0xDBFF and index + 1 < len(units) and 0xDC00 <= units[index + 1] <= 0xDFFF:
            out.append(chr(0x10000 + ((unit - 0xD800) << 10) + (units[index + 1] - 0xDC00)))
            index += 2
            continue
        if 0xD800 <= unit <= 0xDFFF:
            raise ParseError("unpaired surrogate", index)
        out.append(chr(unit))
        index += 1
    return "".join(out)


def _utf16_units(char: str) -> Tuple[int, ...]:
    code = ord(char)
    if code < 0x10000:
        return (code,)
    code -= 0x10000
    return 0xD800 + (code >> 10), 0xDC00 + (code & 0x3FF)


# --------------------------------------------------------------------------- names and descriptors


def is_method_name(name: str, lenient: bool = False) -> bool:
    """A JVMS 4.2.2 method name (no ``. ; [ / < >``) of printable characters without whitespace.

    ``lenient`` accepts any printable name (an explicit request at the cursor).
    """
    if not isinstance(name, str) or not name or len(name) > MAX_NAME or not name.isprintable():
        return False
    return lenient or not any(char in _METHOD_FORBIDDEN or char.isspace() for char in name)


def _is_binary_name(name: str) -> bool:
    """Segments separated by ``/``, each a JVMS unqualified name; whitespace is refused as well (no compiler for
    Android or the desktop JVM emits it in a class name, and it keeps text from passing for a name)."""
    if not name or len(name) > MAX_DESCRIPTOR or not name.isprintable():
        return False
    return all(part and not any(char in _NAME_FORBIDDEN or char.isspace() for char in part)
               for part in name.split("/"))


def is_class_name(name: str) -> bool:
    """A class name as ``FindClass`` takes it: a binary name with ``/`` (``java/lang/String``), or an array
    descriptor (``[Ljava/lang/String;``)."""
    if not isinstance(name, str) or not name:
        return False
    if name.startswith("["):
        try:
            field, end = _field(name, 0)
        except ParseError:
            return False
        return end == len(name)
    return _is_binary_name(name)


def _field(text: str, pos: int) -> Tuple[str, int]:
    """The field descriptor at ``pos`` and the position after it (iterative: array dimensions are a loop)."""
    start = pos
    dimensions = 0
    while pos < len(text) and text[pos] == "[":
        dimensions += 1
        pos += 1
        if dimensions > MAX_DIMENSIONS:
            raise LimitError(f"more than {MAX_DIMENSIONS} array dimensions", start)
    if pos >= len(text):
        raise ParseError("descriptor ends inside a field type", pos)
    char = text[pos]
    if char in PRIMITIVES:
        return text[start:pos + 1], pos + 1
    if char == "L":
        end = text.find(";", pos + 1)
        if end < 0:
            raise ParseError("unterminated class name", pos)
        if not _is_binary_name(text[pos + 1:end]):
            raise ParseError(f"invalid class name {text[pos + 1:end][:64]!r}", pos)
        return text[start:end + 1], end + 1
    raise ParseError(f"invalid type character {char!r}", pos)


def parse_method_descriptor(text: str, allow_fast: bool = True) -> MethodDescriptor:
    """Parse ``(params)ret`` (JVMS 4.3.3); a leading ``!`` marks a legacy fast-native signature.

    Parameters take at most 255 slots (``J`` and ``D`` take two) and a type
    has at most 255 array dimensions.
    """
    if not isinstance(text, str):
        raise TypeError("a descriptor is a str")
    if len(text) > MAX_DESCRIPTOR:
        raise LimitError(f"descriptor longer than {MAX_DESCRIPTOR} characters", 0)
    pos = 0
    fast = False
    if text.startswith("!"):
        if not allow_fast:
            raise ParseError("a fast-native '!' prefix is not allowed here", 0)
        fast = True
        pos = 1
    if pos >= len(text) or text[pos] != "(":
        raise ParseError("a method descriptor starts with '('", pos)
    pos += 1
    params: List[str] = []
    slots = 0
    while True:
        if pos >= len(text):
            raise ParseError("unterminated parameter list", pos)
        if text[pos] == ")":
            pos += 1
            break
        field, pos = _field(text, pos)
        params.append(field)
        slots += 2 if field in ("J", "D") else 1
        if slots > MAX_SLOTS:
            raise LimitError(f"parameters take more than {MAX_SLOTS} slots", pos)
    if pos >= len(text):
        raise ParseError("missing return type", pos)
    if text[pos] == "V":
        ret, pos = "V", pos + 1
    else:
        ret, pos = _field(text, pos)
    if pos != len(text):
        raise ParseError("characters after the return type", pos)
    return MethodDescriptor(tuple(params), ret, fast)


# --------------------------------------------------------------------------- C types and prototypes


def c_type(field: str, jlong_type: str = "jlong") -> str:
    """The JNI C type of a field (or return) descriptor; ``J`` becomes ``jlong_type``."""
    if field == "V":
        return "void"
    if field in PRIMITIVES:
        return jlong_type if field == "J" else PRIMITIVES[field]
    if field.startswith("["):
        element = field[1:]
        return ARRAY_TYPES.get(element, "jobjectArray") if element else _bad(field)
    if field.startswith("L") and field.endswith(";") and len(field) > 2:
        return SPECIAL_CLASSES.get(field[1:-1], "jobject")
    return _bad(field)


def _bad(field: str) -> str:
    raise ValueError(f"not a field descriptor: {field[:64]!r}")


def prototype(desc: MethodDescriptor, stdcall: bool = False, jlong_type: str = "jlong",
              keep_return: bool = False) -> Prototype:
    """``ret name(JNIEnv* env, jobject obj, ...)`` for ``desc`` (``keep_return``: an empty return type)."""
    params: List[Tuple[str, str]] = [("JNIEnv*", "env"), ("jobject", "obj")]
    params.extend((c_type(field, jlong_type), f"arg{index}") for index, field in enumerate(desc.params, 1))
    return Prototype("" if keep_return else c_type(desc.ret, jlong_type), tuple(params), stdcall)


# --------------------------------------------------------------------------- native method names


def _escape(text: str, in_class: bool) -> str:
    out: List[str] = []
    for char in text:
        if char == "/" and in_class:
            out.append("_")
        elif char == "_":
            out.append("_1")
        elif char == ";":
            out.append("_2")
        elif char == "[":
            out.append("_3")
        elif char in _ALNUM:
            out.append(char)
        else:
            out.extend(f"_0{unit:04x}" for unit in _utf16_units(char))
    return "".join(out)


def mangle(class_name: str, method: str, arg_desc: Optional[str] = None) -> str:
    """The JNI short name ``Java_<class>_<method>``, or the long name with ``__<args>`` when ``arg_desc`` is
    given (the parameter part of the descriptor, without parentheses)."""
    short = f"Java_{_escape(class_name, True)}_{_escape(method, False)}"
    if arg_desc is None:
        return short
    return f"{short}__{_escape(arg_desc, True)}"


def _decode_units(text: str, pos: int, args: bool) -> Optional[Tuple[List[List[int]], int, bool]]:
    """Split a mangled name at separators: ``(segments as UTF-16 units, end, long-name separator seen)``."""
    segments: List[List[int]] = [[]]
    size = len(text)
    while pos < size:
        char = text[pos]
        if char != "_":
            if char not in _ALNUM:
                return None
            segments[-1].append(ord(char))
            pos += 1
            continue
        follow = text[pos + 1] if pos + 1 < size else ""
        if follow == "1":
            segments[-1].append(ord("_"))
            pos += 2
        elif follow == "2":
            segments[-1].append(ord(";"))
            pos += 2
        elif follow == "3":
            segments[-1].append(ord("["))
            pos += 2
        elif follow == "0":
            digits = text[pos + 2:pos + 6]
            if len(digits) != 4 or not all(c in _HEX for c in digits):
                return None
            segments[-1].append(int(digits, 16))
            pos += 6
        elif follow == "_":
            if text[pos + 2:pos + 3] in ("0", "1"):
                # a segment that starts with an escape ("_0xxxx" or "_1", as in a package "_x"): argument types
                # never start with a digit
                segments.append([])
                pos += 1
                continue
            if args:
                return None
            return segments, pos + 2, True
        else:
            segments.append([])
            pos += 1
    return segments, pos, False


def _units_text(units: Sequence[int]) -> Optional[str]:
    try:
        return _from_utf16(units)
    except ParseError:
        return None


def decode_export(symbol: str, address: int = 0, pe_x86: bool = False, macho: bool = False) -> Optional[ExportName]:
    """Decode a ``Java_`` export name (``None`` for anything else).

    ``pe_x86`` strips the ``_`` prefix and ``@N`` suffix of 32-bit Windows
    ``__stdcall`` names; ``macho`` strips the ``_`` prefix Mach-O symbols
    carry (``_Java_...`` in a ``.dylib`` or ``.jnilib``).
    """
    if not isinstance(symbol, str) or len(symbol) > 2 * MAX_DESCRIPTOR:
        return None
    name = symbol
    if (pe_x86 or macho) and name.startswith("_Java_"):
        name = name[1:]
    if pe_x86:
        at = name.rfind("@")
        if at > 0 and name[at + 1:].isdigit():
            name = name[:at]
    if not name.startswith("Java_"):
        return None
    decoded = _decode_units(name, 5, False)
    if decoded is None:
        return None
    segments, end, long_name = decoded
    parts = [_units_text(units) for units in segments]
    if len(parts) < 2 or any(not part for part in parts):
        return None
    texts = [part for part in parts if part is not None]
    method = texts[-1]
    if not is_method_name(method) or not all(_is_binary_name(part) for part in texts[:-1]):
        return None
    class_name = "/".join(texts[:-1])
    arg_desc = None
    if long_name:
        decoded = _decode_units(name, end, True)
        if decoded is None:
            return None
        arg_segments, _end, _long = decoded
        pieces = [_units_text(units) for units in arg_segments]
        if any(piece is None for piece in pieces):
            return None
        arg_desc = "/".join(piece for piece in pieces if piece is not None)
        try:
            parse_method_descriptor(f"({arg_desc})V", allow_fast=False)
        except ParseError:
            return None
    return ExportName(symbol, address, class_name, method, arg_desc)


# --------------------------------------------------------------------------- registration helpers


@dataclass(frozen=True, slots=True)
class WrapperSpec:
    """How a named function takes part in registration.

    ``role`` is ``register`` (``clazz``, ``methods``, ``count`` are
    parameter indexes; ``class_is_string`` when the class is passed by
    name), ``findclass`` (``clazz`` is the index of the name), ``ref``
    (``NewGlobalRef``/``NewLocalRef``: ``clazz`` is the index of the
    object) or ``objectclass`` (``GetObjectClass``).
    """

    role: str
    label: str
    clazz: int = 1
    methods: int = 2
    count: int = 3
    class_is_string: bool = False


#: ``(how, pattern, spec)``: ``prefix`` matches the mangled name, ``suffix`` the demangled one without its
#: parameter list, ``exact`` the whole (normalized) name.
WRAPPERS: Tuple[Tuple[str, str, WrapperSpec], ...] = (
    ("exact", "jniRegisterNativeMethods",
     WrapperSpec("register", "jniRegisterNativeMethods", class_is_string=True)),
    ("prefix", "_ZN7android14AndroidRuntime21registerNativeMethods",
     WrapperSpec("register", "AndroidRuntime::registerNativeMethods", class_is_string=True)),
    ("suffix", "AndroidRuntime::registerNativeMethods",
     WrapperSpec("register", "AndroidRuntime::registerNativeMethods", class_is_string=True)),
    ("prefix", "_ZN7_JNIEnv15RegisterNatives", WrapperSpec("register", "_JNIEnv::RegisterNatives")),
    ("suffix", "_JNIEnv::RegisterNatives", WrapperSpec("register", "_JNIEnv::RegisterNatives")),
    ("prefix", "_ZN7_JNIEnv9FindClass", WrapperSpec("findclass", "_JNIEnv::FindClass")),
    ("suffix", "_JNIEnv::FindClass", WrapperSpec("findclass", "_JNIEnv::FindClass")),
    ("prefix", "_ZN7_JNIEnv12NewGlobalRef", WrapperSpec("ref", "_JNIEnv::NewGlobalRef")),
    ("suffix", "_JNIEnv::NewGlobalRef", WrapperSpec("ref", "_JNIEnv::NewGlobalRef")),
    ("prefix", "_ZN7_JNIEnv11NewLocalRef", WrapperSpec("ref", "_JNIEnv::NewLocalRef")),
    ("suffix", "_JNIEnv::NewLocalRef", WrapperSpec("ref", "_JNIEnv::NewLocalRef")),
    ("prefix", "_ZN7_JNIEnv14GetObjectClass", WrapperSpec("objectclass", "_JNIEnv::GetObjectClass")),
    ("suffix", "_JNIEnv::GetObjectClass", WrapperSpec("objectclass", "_JNIEnv::GetObjectClass")),
)


def _normalize(name: str) -> str:
    name = name.strip()
    for prefix in ("j_", "__imp_", "_imp_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    for marker in ("@@", "@plt", "@"):
        at = name.find(marker)
        if at > 0:
            name = name[:at]
    if name.startswith("__Z") or name.startswith("_jniRegisterNativeMethods"):
        name = name[1:]  # Mach-O adds an underscore
    return name


def wrapper_role(name: str) -> Optional[WrapperSpec]:
    """The registration role of the function named ``name`` (raw or demangled), if any."""
    if not isinstance(name, str) or not name or len(name) > MAX_DESCRIPTOR:
        return None
    norm = _normalize(name)
    plain = norm.split("(", 1)[0].strip()
    for how, pattern, spec in WRAPPERS:
        if how == "exact" and plain == pattern:
            return spec
        if how == "prefix" and norm.startswith(pattern):
            return spec
        if how == "suffix" and (plain == pattern or plain.endswith("::" + pattern) or plain.endswith(" " + pattern)):
            return spec
    return None


# --------------------------------------------------------------------------- fallback C types

#: ``(name, names it uses, declaration)``, written from the JNI Specification's type tables.  Only the names a
#: view lacks are defined (see :func:`fallback_source`); ``JNIEnv`` is an opaque pointer here.
FALLBACK_TYPES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("jboolean", (), "typedef uint8_t jboolean;"),
    ("jbyte", (), "typedef int8_t jbyte;"),
    ("jchar", (), "typedef uint16_t jchar;"),
    ("jshort", (), "typedef int16_t jshort;"),
    ("jint", (), "typedef int32_t jint;"),
    ("jlong", (), "typedef int64_t jlong;"),
    ("jfloat", (), "typedef float jfloat;"),
    ("jdouble", (), "typedef double jdouble;"),
    ("jsize", ("jint",), "typedef jint jsize;"),
    ("jobject", (), "typedef void* jobject;"),
    ("jclass", ("jobject",), "typedef jobject jclass;"),
    ("jstring", ("jobject",), "typedef jobject jstring;"),
    ("jthrowable", ("jobject",), "typedef jobject jthrowable;"),
    ("jweak", ("jobject",), "typedef jobject jweak;"),
    ("jarray", ("jobject",), "typedef jobject jarray;"),
    ("jobjectArray", ("jarray",), "typedef jarray jobjectArray;"),
    ("jbooleanArray", ("jarray",), "typedef jarray jbooleanArray;"),
    ("jbyteArray", ("jarray",), "typedef jarray jbyteArray;"),
    ("jcharArray", ("jarray",), "typedef jarray jcharArray;"),
    ("jshortArray", ("jarray",), "typedef jarray jshortArray;"),
    ("jintArray", ("jarray",), "typedef jarray jintArray;"),
    ("jlongArray", ("jarray",), "typedef jarray jlongArray;"),
    ("jfloatArray", ("jarray",), "typedef jarray jfloatArray;"),
    ("jdoubleArray", ("jarray",), "typedef jarray jdoubleArray;"),
    ("JNIEnv", (), "typedef void* JNIEnv;"),
    ("JNINativeMethod", (), "struct JNINativeMethod { char* name; char* signature; void* fnPtr; };"),
)
TYPE_NAMES: Tuple[str, ...] = tuple(name for name, _uses, _text in FALLBACK_TYPES)


def fallback_source(missing: Iterable[str]) -> str:
    """C declarations for the ``missing`` type names, in dependency order (names a view has are not repeated)."""
    wanted = set(missing)
    unknown = wanted - set(TYPE_NAMES)
    if unknown:
        raise ValueError(f"no fallback for {sorted(unknown)}")
    return "\n".join(text for name, _uses, text in FALLBACK_TYPES if name in wanted)
