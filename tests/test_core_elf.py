from __future__ import annotations

import struct

import pytest

import elfgen
from jni_natives.core import elf
from jni_natives.core.errors import LimitError, ParseError


def _info(lib):
    return elf.parse_elf(lib.read, len(lib.data))


@pytest.mark.parametrize("is64, big, machine", [(True, False, 183), (False, False, 40), (True, True, 62),
                                                (False, True, 3), (True, False, 243)])
def test_parse_synthetic_libraries(is64, big, machine):
    lib = elfgen.make_library(is64=is64, big_endian=big, machine=machine)
    info = _info(lib)
    assert (info.is64, info.big_endian, info.machine, info.elf_type) == (is64, big, machine, 3)
    assert info.ptrsize == (8 if is64 else 4) and info.link_base == 0
    assert [s.vaddr for s in info.loads] == [0, 0x1000 + elfgen.TEXT_DELTA, 0x2000 + elfgen.DATA_DELTA]
    assert info.loads[1].flags == 5 and info.dynamic[elf.DT["ANDROID_RELA"]] > 0
    assert info.machine_name == elf.MACHINES[machine]


def test_vaddr_to_offset_maps_only_file_backed_bytes():
    info = _info(elfgen.make_library())
    data = info.loads[2]
    assert elf.vaddr_to_offset(info, data.vaddr + 8, 8) == data.offset + 8
    assert elf.vaddr_to_offset(info, data.vaddr + data.filesz - 4, 8) is None  # crosses into the zero-filled tail
    assert elf.vaddr_to_offset(info, 0x900000) is None and elf.vaddr_to_offset(info, 0, -1) is None


def test_missing_dynamic_segment():
    lib = elfgen.make_library()
    at = elfgen.phdr_offset(lib) + 3 * 56
    data = elfgen.patch(lib.data, at, struct.pack("<I", 6))  # PT_DYNAMIC -> PT_PHDR
    info = elf.parse_elf(lambda o, s: data[o:o + s], len(data))
    assert info.dynamic == {} and elf.packed_blobs(info, lambda o, s: data[o:o + s]) == ((), ())


@pytest.mark.parametrize("packing, kind", [("aps2-rela", "APS2 RELA"), ("aps2-rel", "APS2 REL"), ("relr", "RELR"),
                                           ("android-relr", "Android RELR"), ("rela", "RELA"), ("rel", "REL")])
def test_both_tag_families_are_found(packing, kind):
    lib = elfgen.make_library(packing=packing, is64=packing != "aps2-rel", machine=183 if packing != "aps2-rel" else 40)
    blobs, notes = elf.packed_blobs(_info(lib), lib.read)
    assert [b.kind for b in blobs] == [kind] and notes == ()
    assert blobs[0].data == lib.blob


def test_inflated_and_unmapped_blob_sizes_become_notes():
    huge = elfgen.make_library(extra_dynamic=[(elfgen.DT_RELR, 0x100), (elfgen.DT_RELRSZ, 1 << 40)])
    _blobs, notes = elf.packed_blobs(_info(huge), huge.read)
    assert any("64 MiB" in note for note in notes)
    outside = elfgen.make_library(extra_dynamic=[(elfgen.DT_RELR, 0x700000), (elfgen.DT_RELRSZ, 16)])
    _blobs, notes = elf.packed_blobs(_info(outside), outside.read)
    assert any("not mapped" in note for note in notes)
    no_size = elfgen.make_library(extra_dynamic=[(elfgen.DT_RELR, 0x100)])
    _blobs, notes = elf.packed_blobs(_info(no_size), no_size.read)
    assert any("without DT_RELRSZ" in note for note in notes)


def test_relr_entry_size_must_be_the_pointer_size():
    lib = elfgen.make_library(packing="relr")
    data = lib.data.replace(struct.pack("<QQ", elfgen.DT_RELRENT, 8), struct.pack("<QQ", elfgen.DT_RELRENT, 4))
    blobs, notes = elf.packed_blobs(elf.parse_elf(lambda o, s: data[o:o + s], len(data)), lambda o, s: data[o:o + s])
    assert blobs == () and any("entry size 4" in note for note in notes)


def test_short_reads_while_reading_a_blob_are_notes():
    lib = elfgen.make_library()
    info = _info(lib)
    calls = []

    def flaky(offset, size):
        calls.append(offset)
        return lib.data[offset:offset + size - 1]

    blobs, notes = elf.packed_blobs(info, flaky)
    assert blobs == () and any("short read" in note for note in notes)


def test_dynsym_values():
    lib = elfgen.make_library()
    info = _info(lib)
    assert elf.dynsym_value(info, lib.read, 1) == lib.symbol_value
    assert elf.dynsym_value(info, lib.read, 2) is None  # undefined
    assert elf.dynsym_value(info, lib.read, 0) is None and elf.dynsym_value(info, lib.read, 3) is None  # hash bound
    small = elfgen.make_library(is64=False, machine=40, big_endian=True)
    assert elf.dynsym_value(_info(small), small.read, 1) == small.symbol_value


def test_dynsym_without_a_hash_table_is_bounded_by_the_string_table_or_the_segment():
    lib = elfgen.make_library(hash_table=False)
    info = _info(lib)
    assert elf.dynsym_value(info, lib.read, 1) == lib.symbol_value
    assert elf.dynsym_value(info, lib.read, 10_000) is None
    plain = elf.ElfInfo(info.is64, info.big_endian, info.machine, 3, info.loads,
                        {elf.DT["SYMTAB"]: info.dynamic[elf.DT["SYMTAB"]], elf.DT["SYMENT"]: 7}, info.file_size)
    assert elf.dynsym_value(plain, lib.read, 1) is None
    nothing = elf.ElfInfo(True, False, 183, 3, info.loads, {}, info.file_size)
    assert elf.dynsym_value(nothing, lib.read, 1) is None


def test_dynsym_with_unreadable_hash_or_entry():
    lib = elfgen.make_library()
    info = _info(lib)
    dynamic = dict(info.dynamic)
    dynamic[elf.DT["HASH"]] = 0x7000000
    moved = elf.ElfInfo(True, False, 183, 3, info.loads, dynamic, info.file_size)
    assert elf.dynsym_value(moved, lib.read, 1) == lib.symbol_value  # an unmapped hash table is not a bound
    assert elf.dynsym_value(info, lambda o, s: b"", 1) is None
    dynamic[elf.DT["HASH"]] = info.dynamic[elf.DT["HASH"]]
    dynamic[elf.DT["SYMTAB"]] = 0x7000000
    assert elf.dynsym_value(elf.ElfInfo(True, False, 183, 3, info.loads, dynamic, info.file_size), lib.read, 1) is None


@pytest.mark.parametrize("data, message", [
    (b"\0" * 10, "too small"),
    (b"MZ" + b"\0" * 80, "not an ELF"),
    (b"\x7fELF\x03\x01" + b"\0" * 80, "class"),
    (b"\x7fELF\x02\x03" + b"\0" * 80, "data encoding"),
    (b"\x7fELF\x02\x01" + b"\0" * 50, "past the end"),
])
def test_bad_headers(data, message):
    with pytest.raises(ParseError, match=message):
        elf.parse_elf(lambda o, s: data[o:o + s], len(data))


def test_inflated_program_header_fields():
    lib = elfgen.make_library()
    many = elfgen.patch(lib.data, 0x38, struct.pack("<H", 0xFFFF))
    with pytest.raises(LimitError):
        elf.parse_elf(lambda o, s: many[o:o + s], len(many))
    wrong = elfgen.patch(lib.data, 0x36, struct.pack("<H", 40))
    with pytest.raises(ParseError, match="does not match"):
        elf.parse_elf(lambda o, s: wrong[o:o + s], len(wrong))
    far = elfgen.patch(lib.data, 0x20, struct.pack("<Q", 1 << 40))
    with pytest.raises(ParseError, match="outside the file"):
        elf.parse_elf(lambda o, s: far[o:o + s], len(far))


def test_huge_segment_sizes_are_clamped_to_the_file():
    lib = elfgen.make_library()
    at = elfgen.phdr_offset(lib) + 2 * 56
    data = elfgen.patch(lib.data, at + 32, struct.pack("<QQ", 1 << 62, 1 << 62))
    info = elf.parse_elf(lambda o, s: data[o:o + s], len(data))
    assert info.loads[2].filesz == len(data) - info.loads[2].offset
    off = elfgen.patch(lib.data, at + 8, struct.pack("<Q", 1 << 50))
    info = elf.parse_elf(lambda o, s: off[o:o + s], len(off))
    assert info.loads[2].filesz == 0


def test_too_many_dynamic_entries_are_clamped_with_a_note_and_failing_reads():
    lib = elfgen.make_library()
    at = elfgen.phdr_offset(lib) + 3 * 56
    data = elfgen.patch(lib.data + b"\x01" * (16 * (elf.MAX_DYNAMIC + 1)), at + 8, struct.pack("<Q", len(lib.data)))
    data = elfgen.patch(data, at + 32, struct.pack("<Q", 16 * (elf.MAX_DYNAMIC + 2)))
    calls = []

    def read(offset, size):
        calls.append(size)
        return data[offset:offset + size]

    info = elf.parse_elf(read, len(data))  # never DT_NULL: exactly MAX_DYNAMIC entries are read, in chunks
    assert info.notes == (f"PT_DYNAMIC claims {elf.MAX_DYNAMIC + 1} entries; at most {elf.MAX_DYNAMIC} were read",)
    assert dict(info.dynamic) == {0x0101010101010101: 0x0101010101010101}
    assert max(calls) <= 16 * elf.DYNAMIC_CHUNK

def test_a_forged_dynamic_size_does_not_hide_the_packed_relocations():
    """The loader ignores PT_DYNAMIC's p_filesz and stops at DT_NULL; so does the parser."""
    from jni_natives.core import relocs

    lib = elfgen.make_library(packing="aps2-rela")
    at = elfgen.phdr_offset(lib) + 3 * 56
    data = elfgen.patch(lib.data, at + 32, struct.pack("<Q", 0xFFFFFFFF)) + b"\0" * (1 << 20)
    read = lambda offset, size: data[offset:offset + size]  # noqa: E731
    info = elf.parse_elf(read, len(data))
    assert info.dynamic[elf.DT["ANDROID_RELA"]] > 0
    assert len(info.notes) == 1 and info.notes[0].endswith(f"at most {elf.MAX_DYNAMIC} were read")
    image = elf.map_image(info, read)
    overlay, summary = relocs.overlay_for_elf(info, read, image, 0)
    assert summary.sources[0].overlaid == 9 and image.with_overlay(overlay).ptr(lib.table + 16) == lib.functions[0]
    assert summary.notes[0] == info.notes[0]


def test_failing_reads():
    lib = elfgen.make_library()

    def broken(offset, size):
        raise OSError("disk gone")

    with pytest.raises(ParseError, match="could not read"):
        elf.parse_elf(broken, 4096)
    with pytest.raises(ValueError):
        elf.parse_elf(lib.read, -1)
    with pytest.raises(ParseError, match="short read"):
        elf.read_exact(lambda o, s: b"x", 0, 4, 10)
    with pytest.raises(ParseError, match="outside the file"):
        elf.read_exact(lib.read, 8, 4, 10)


def test_map_image_and_its_limit():
    lib = elfgen.make_library(is64=False, machine=40)
    info = _info(lib)
    image = elf.map_image(info, lib.read, 0x100000)
    assert image.thumb and image.ptrsize == 4
    assert [r.start for r in image.regions] == [0x100000, 0x105000, 0x10A000]
    assert [r.executable for r in image.regions] == [False, True, False]
    with pytest.raises(LimitError):
        elf.map_image(info, lib.read, 0, max_bytes=16)


def test_link_base_aligns_down():
    info = elf.ElfInfo(True, False, 183, 3, (elf.Segment(0x10234, 0, 1, 1, 4, 0x1000),), {}, 1)
    assert info.link_base == 0x10000
    odd = elf.ElfInfo(True, False, 183, 3, (elf.Segment(0x10234, 0, 1, 1, 4, 0x1001),), {}, 1)
    assert odd.link_base == 0x10234 and elf.ElfInfo(True, False, 9, 3, (), {}, 1).link_base == 0
    assert elf.ElfInfo(True, False, 9, 3, (), {}, 1).machine_name == "machine 9"


def _with_loads(lib, loads):
    """``lib`` with its program header table replaced by ``loads`` (``(offset, vaddr, filesz, memsz, flags)``),
    appended at the end of the file."""
    phoff = len(lib.data)
    table = b"".join(struct.pack("<IIQQQQQQ", 1, flags, offset, vaddr, vaddr, filesz, memsz, 0x1000)
                     for offset, vaddr, filesz, memsz, flags in loads)
    data = elfgen.patch(lib.data, 0x20, struct.pack("<Q", phoff))
    data = elfgen.patch(data, 0x38, struct.pack("<H", len(loads))) + table
    return data


def test_many_and_overlapping_segments_are_found_by_binary_search():
    lib = elfgen.make_library()
    loads = [(0, 0x100000 + 0x1000 * i, 0, 0x10, 4) for i in range(4000)] + [(0x10, 0x10, 0x100, 0x100, 4)]
    data = _with_loads(lib, loads)
    info = elf.parse_elf(lambda o, s: data[o:o + s], len(data))
    assert len(info.loads) == elf.MAX_PHNUM - 95 and elf.vaddr_to_offset(info, 0x20, 8) == 0x20
    assert elf.vaddr_to_offset(info, 0x100000 + 0x5000) is None  # an empty segment maps nothing
    # an earlier, longer segment that contains the address is still found when segments overlap
    overlap = _with_loads(lib, [(0x0, 0x1000, 0x400, 0x400, 4), (0x800, 0x1100, 0x8, 0x8, 4)])
    info = elf.parse_elf(lambda o, s: overlap[o:o + s], len(overlap))
    assert elf.vaddr_to_offset(info, 0x1200, 8) == 0x200 and elf.vaddr_to_offset(info, 0x1100, 8) == 0x800
    assert elf.vaddr_to_offset(info, 0x0fff) is None


def test_segments_that_map_the_same_bytes_share_them_and_are_capped():
    lib = elfgen.make_library()
    size = len(lib.data)
    data = _with_loads(lib, [(0, 0x1000000 * (i + 1), size, size, 4) for i in range(8)])
    read = lambda offset, length: data[offset:offset + length]  # noqa: E731
    info = elf.parse_elf(read, len(data))
    assert elf.image_limit(len(data)) == 4 * len(data) + (1 << 20)
    image = elf.map_image(info, read)  # 8 copies of the file stay under four times the file plus 1 MiB
    assert len(image.regions) == 8 and all(r.data is image.regions[0].data for r in image.regions)
    many = _with_loads(lib, [(0, 0x1000000 * (i + 1), size, size, 4) for i in range(4000)])
    info = elf.parse_elf(lambda o, s: many[o:o + s], len(many))
    with pytest.raises(LimitError, match="bytes of segments"):
        elf.map_image(info, lambda o, s: many[o:o + s])
    assert elf.image_limit(1 << 40) == elf.MAX_IMAGE and elf.image_limit(-5) == 1 << 20
