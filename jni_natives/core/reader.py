"""A bounds-checked reader over a byte buffer.

Every read checks the remaining length first, so a truncated or crafted
input raises :class:`ParseError` and never ``IndexError`` or
``struct.error``.  LEB128 values are limited to 10 bytes and to the 64-bit
range, so a run of continuation bytes cannot build an unbounded integer.
"""

from __future__ import annotations

import struct
from typing import Union

from .errors import LimitError, ParseError

__all__ = ["ByteReader", "MAX_LEB_BYTES"]

#: Longest LEB128 encoding accepted (enough for any 64-bit value).
MAX_LEB_BYTES = 10

_U64 = 1 << 64
_S64_MIN = -(1 << 63)

Buffer = Union[bytes, bytearray, memoryview]


class ByteReader:
    """Sequential little- or big-endian reads from ``data`` starting at ``offset``.

    ``base`` is added to positions in error messages (the file offset of
    ``data``), so errors point into the original input.
    """

    __slots__ = ("_data", "_pos", "_order", "base")

    def __init__(self, data: Buffer, offset: int = 0, *, big_endian: bool = False, base: int = 0) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("ByteReader needs bytes, bytearray or memoryview")
        view = memoryview(data)
        if view.ndim != 1 or view.itemsize != 1:
            view = view.cast("B")
        self._data = view.toreadonly()
        if not isinstance(offset, int) or offset < 0 or offset > len(self._data):
            raise ParseError(f"start offset {offset!r} outside a buffer of {len(self._data)} bytes", base)
        self._pos = offset
        self._order = ">" if big_endian else "<"
        self.base = base

    # ------------------------------------------------------------------ position

    def __len__(self) -> int:
        return len(self._data)

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int) -> None:
        if not isinstance(offset, int) or not 0 <= offset <= len(self._data):
            raise ParseError(f"seek to {offset!r} outside a buffer of {len(self._data)} bytes", self.base)
        self._pos = offset

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    # ------------------------------------------------------------------ raw reads

    def _need(self, size: int) -> int:
        if size < 0:
            raise ParseError(f"negative read size {size}", self.base + self._pos)
        if size > len(self._data) - self._pos:
            raise ParseError(f"read of {size} bytes past the end ({self.remaining} left)", self.base + self._pos)
        start = self._pos
        self._pos += size
        return start

    def take(self, size: int) -> bytes:
        """The next ``size`` bytes."""
        start = self._need(size)
        return bytes(self._data[start:start + size])

    def skip(self, size: int) -> None:
        self._need(size)

    def _unpack(self, fmt: str, size: int) -> int:
        start = self._need(size)
        return struct.unpack_from(self._order + fmt, self._data, start)[0]

    def u8(self) -> int:
        start = self._need(1)
        return self._data[start]

    def u16(self) -> int:
        return self._unpack("H", 2)

    def u32(self) -> int:
        return self._unpack("I", 4)

    def u64(self) -> int:
        return self._unpack("Q", 8)

    def s32(self) -> int:
        return self._unpack("i", 4)

    def s64(self) -> int:
        return self._unpack("q", 8)

    def word(self, size: int) -> int:
        """An unsigned 4- or 8-byte value."""
        if size == 4:
            return self.u32()
        if size == 8:
            return self.u64()
        raise ValueError(f"word size must be 4 or 8, not {size!r}")

    # ------------------------------------------------------------------ LEB128

    def _leb_bytes(self) -> tuple:
        start = self._pos
        value = 0
        shift = 0
        for count in range(MAX_LEB_BYTES):
            if self._pos >= len(self._data):
                raise ParseError("truncated LEB128 value", self.base + start)
            byte = self._data[self._pos]
            self._pos += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                return value, shift, byte
        raise LimitError(f"LEB128 value longer than {MAX_LEB_BYTES} bytes", self.base + start)

    def uleb128(self) -> int:
        start = self._pos
        value, _shift, _last = self._leb_bytes()
        if value >= _U64:
            raise ParseError("ULEB128 value exceeds 64 bits", self.base + start)
        return value

    def sleb128(self) -> int:
        start = self._pos
        value, shift, last = self._leb_bytes()
        if last & 0x40:
            value -= 1 << shift
        if not _S64_MIN <= value < _U64:
            raise ParseError("SLEB128 value exceeds 64 bits", self.base + start)
        return value

    # ------------------------------------------------------------------ strings

    def cstring(self, limit: int = 4096) -> bytes:
        """The bytes up to the next NUL (which is consumed), at most ``limit`` of them."""
        if limit < 0:
            raise ValueError("limit must not be negative")
        start = self._pos
        end = min(len(self._data), start + limit + 1)
        for index in range(start, end):
            if self._data[index] == 0:
                self._pos = index + 1
                return bytes(self._data[start:index])
        if end - start <= limit:
            raise ParseError("unterminated string", self.base + start)
        raise LimitError(f"string longer than {limit} bytes", self.base + start)
