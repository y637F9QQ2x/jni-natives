from __future__ import annotations

import pytest

from elfgen import sleb, uleb
from jni_natives.core.errors import LimitError, ParseError
from jni_natives.core.reader import ByteReader


@pytest.mark.parametrize("value", [0, 1, 63, 64, 127, 128, 255, 624485, (1 << 32) - 1, 1 << 63, (1 << 64) - 1])
def test_uleb128_round_trip(value):
    reader = ByteReader(uleb(value))
    assert reader.uleb128() == value and reader.remaining == 0


@pytest.mark.parametrize("value", [0, 1, -1, 63, -64, 64, -65, 127, -128, 0x84A8, -123456, (1 << 63) - 1, -(1 << 63)])
def test_sleb128_round_trip(value):
    reader = ByteReader(sleb(value))
    assert reader.sleb128() == value and reader.remaining == 0


def test_sleb128_accepts_unsigned_64_bit_values():
    reader = ByteReader(sleb((1 << 64) - 1))
    assert reader.sleb128() == (1 << 64) - 1


def test_known_leb128_encodings():
    assert ByteReader(bytes([0xE5, 0x8E, 0x26])).uleb128() == 624485
    assert ByteReader(bytes([0xC0, 0xBB, 0x78])).sleb128() == -123456
    assert ByteReader(bytes([0x7F])).sleb128() == -1
    assert ByteReader(bytes([0xA8, 0x89, 0x02])).sleb128() == 0x84A8


def test_leb128_longer_than_ten_bytes_is_refused():
    with pytest.raises(LimitError):
        ByteReader(b"\x80" * 10 + b"\x00").uleb128()
    with pytest.raises(LimitError):
        ByteReader(b"\xff" * 11).sleb128()


def test_leb128_beyond_64_bits_is_refused():
    with pytest.raises(ParseError, match="64 bits"):
        ByteReader(b"\xff" * 9 + b"\x7f").uleb128()
    with pytest.raises(ParseError, match="64 bits"):
        ByteReader(b"\xff" * 9 + b"\x3f").sleb128()
    with pytest.raises(ParseError, match="64 bits"):
        ByteReader(b"\x80" * 9 + b"\x40").sleb128()


def test_truncated_leb128():
    with pytest.raises(ParseError, match="truncated"):
        ByteReader(b"\x80\x80").uleb128()
    with pytest.raises(ParseError, match="truncated"):
        ByteReader(b"").sleb128()


def test_fixed_width_reads_in_both_byte_orders():
    data = bytes(range(1, 17))
    little = ByteReader(data)
    assert (little.u8(), little.u16(), little.u32()) == (0x01, 0x0302, 0x07060504)
    assert little.u64() == 0x0F0E0D0C0B0A0908
    big = ByteReader(data, big_endian=True)
    assert (big.u8(), big.u16(), big.u32()) == (0x01, 0x0203, 0x04050607)
    assert big.u64() == 0x08090A0B0C0D0E0F
    signed = ByteReader(b"\xff\xff\xff\xff" + b"\xfe" + b"\xff" * 7)
    assert signed.s32() == -1 and signed.s64() == -2


def test_word_reads_pointer_sized_values():
    reader = ByteReader(b"\x01\x00\x00\x00" + b"\x02" + b"\x00" * 7)
    assert reader.word(4) == 1 and reader.word(8) == 2
    with pytest.raises(ValueError):
        reader.word(2)


def test_short_reads_raise_parse_error_with_the_position():
    reader = ByteReader(b"\x01\x02\x03", base=0x100)
    reader.u16()
    with pytest.raises(ParseError, match="past the end") as info:
        reader.u32()
    assert info.value.offset == 0x102
    with pytest.raises(ParseError):
        reader.take(2)
    with pytest.raises(ParseError, match="negative"):
        reader.take(-1)
    assert reader.take(1) == b"\x03" and reader.remaining == 0
    with pytest.raises(ParseError):
        reader.u8()


def test_seek_tell_skip_and_bounds():
    reader = ByteReader(bytearray(b"abcdef"), 2)
    assert reader.tell() == 2 and len(reader) == 6
    reader.skip(2)
    assert reader.take(2) == b"ef"
    reader.seek(0)
    assert reader.take(1) == b"a"
    reader.seek(6)
    assert reader.remaining == 0
    for bad in (-1, 7, "1"):
        with pytest.raises(ParseError):
            reader.seek(bad)
    with pytest.raises(ParseError):
        ByteReader(b"ab", 3)


def test_reader_accepts_memoryviews_of_any_shape():
    view = memoryview(bytes(range(8))).cast("H")
    reader = ByteReader(view)
    assert len(reader) == 8 and reader.take(3) == b"\x00\x01\x02"
    with pytest.raises(TypeError):
        ByteReader("text")  # type: ignore[arg-type]


def test_cstring_limits():
    reader = ByteReader(b"abc\0def\0" + b"x" * 10)
    assert reader.cstring() == b"abc" and reader.cstring(3) == b"def"
    with pytest.raises(ParseError, match="unterminated"):
        ByteReader(b"xyz").cstring(10)
    with pytest.raises(LimitError):
        ByteReader(b"x" * 10 + b"\0").cstring(4)
    with pytest.raises(ValueError):
        ByteReader(b"\0").cstring(-1)
    assert ByteReader(b"\0").cstring(0) == b""
