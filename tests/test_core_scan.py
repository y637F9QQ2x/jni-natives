from __future__ import annotations

import os
import struct

import pytest

import elfgen
from elfgen import CODE, DATA, table_image
from jni_natives.core import elf, relocs, scan
from jni_natives.core.errors import AnalysisCancelled, ParseError
from jni_natives.core.memory import MemoryImage, Region, RelocOverlay

THREE = [("add", "(II)I", 0x10), ("echo", "(Ljava/lang/String;)Ljava/lang/String;", 0x20), ("mix", "(JD)J", 0x30)]


@pytest.mark.parametrize("ptrsize, big", [(8, False), (4, False), (8, True), (4, True)])
def test_one_table_in_every_layout(ptrsize, big):
    image, table, _where = table_image(THREE, ptrsize=ptrsize, big_endian=big, data_prefix=3)
    result = scan.find_tables(image, None)
    assert [t.address for t in result.tables] == [table] and not result.truncated
    (found,) = result.tables
    assert [(e.name, e.signature, e.function) for e in found.entries] == [
        ("add", "(II)I", CODE + 0x10), ("echo", "(Ljava/lang/String;)Ljava/lang/String;", CODE + 0x20),
        ("mix", "(JD)J", CODE + 0x30)]
    assert found.stride == 3 * ptrsize and found.origin == "scan" and result.scanned > 0


def test_tables_reached_only_through_the_overlay():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    data = [(lib.table, lib.table + 0x100)]
    assert scan.find_tables(image, data).tables == ()
    overlay, _summary = relocs.overlay_for_elf(info, lib.read, image, 0)
    (table,) = scan.find_tables(image.with_overlay(overlay), data).tables
    assert [e.function for e in table.entries] == lib.functions


def test_single_entry_table_and_ranges():
    image, table, _where = table_image(THREE[:1])
    assert len(scan.find_tables(image, [(DATA, DATA + 0x100)]).tables[0].entries) == 1
    assert scan.find_tables(image, [(CODE, CODE + 0x100)]).tables == ()


def test_thumb_function_pointers():
    image, _table, _where = table_image([("add", "(II)I", 0x11), ("sub", "(II)I", 0x20)], ptrsize=4, thumb=True)
    (table,) = scan.find_tables(image, None).tables
    assert [(e.function, e.thumb, e.fn_ptr) for e in table.entries] == [(CODE + 0x10, True, CODE + 0x11),
                                                                        (CODE + 0x20, False, CODE + 0x20)]
    plain, _table, _where = table_image([("add", "(II)I", 0x11)], ptrsize=4)
    (table,) = scan.find_tables(plain, None).tables  # not ARM: an odd pointer is an odd function address
    assert [(e.function, e.thumb) for e in table.entries] == [(CODE + 0x11, False)]


def test_odd_x86_function_pointers_keep_their_tables_whole():
    """x86 functions need no alignment (-Os, MSVC incremental-link thunks on a 5-byte stride)."""
    rows = [("add", "(II)I", 0x10), ("sub", "(II)I", 0x15), ("mul", "(II)I", 0x1A), ("neg", "(I)I", 0x1F)]
    for ptrsize in (4, 8):
        image, table, _where = table_image(rows, ptrsize=ptrsize)
        (found,) = scan.find_tables(image, None).tables
        assert found.address == table and [e.function for e in found.entries] == [CODE + f for _n, _s, f in rows]
        assert len(scan.parse_table_at(image, table, 4).entries) == 4


def test_strings_in_an_executable_region_are_accepted():
    image, table, _where = table_image(THREE, strings_in_code=True)
    assert [t.address for t in scan.find_tables(image, [(DATA, DATA + 0x100)]).tables] == [table]


@pytest.mark.parametrize("entry", [
    ("<init>", "()V", 0x10), ("a.b", "()V", 0x10), ("ok", "(Q)V", 0x10), ("ok", "II", 0x10),
    ("ok", "(I)V", 0x9000), ("", "()V", 0x10), ("bad\x01", "()V", 0x10), ("ok", "(I)V", -CODE + 0x3000),
])
def test_near_miss_triples_are_rejected(entry):
    image, _table, _where = table_image([entry])
    assert scan.find_tables(image, None).tables == ()


def test_invalid_strings_are_rejected():
    image, table, where = table_image([("ok", "(I)V", 0x10)])
    assert scan.read_entry(image, table) is not None
    strings = b"\xc3(\x00" + b"x" * 5000 + b"\x00"
    bad_name = struct.pack("<3Q", 0x8000, where["(I)V"], CODE)
    long_sig = struct.pack("<3Q", where["ok"], 0x8003, CODE)
    unmapped = struct.pack("<3Q", 0x9999_0000, where["(I)V"], CODE)
    rows = Region(0xA000, bad_name + long_sig + unmapped, "rows", True, True)
    image = MemoryImage(list(image.regions) + [Region(0x8000, strings, "strings2"), rows], ptrsize=8)
    assert [scan.read_entry(image, 0xA000 + 24 * i) for i in range(3)] == [None, None, None]
    assert scan.read_entry(image, 0xA000 + 72) is None and scan.read_entry(image, -5) is None


def test_runs_with_gaps_become_separate_tables_and_overlapping_phases_are_ignored():
    image, table, where = table_image(THREE)
    row = lambda name, sig, fn: [where[name], where[sig], CODE + fn]  # noqa: E731
    # table A (2 entries), three zero slots, table B (1 entry), then a run shifted by one slot inside table C
    slots = row("add", "(II)I", 0x10) + row("echo", "(Ljava/lang/String;)Ljava/lang/String;", 0x20) + [0, 0, 0]
    slots += row("mix", "(JD)J", 0x30) + [0]
    data = b"".join(struct.pack("<Q", v) for v in slots)
    regions = [r for r in image.regions if r.name != "data"] + [Region(DATA, data, "data", True, True)]
    tables = scan.find_tables(MemoryImage(regions, ptrsize=8), None).tables
    assert [(t.address, len(t.entries)) for t in tables] == [(DATA, 2), (DATA + 72, 1)]


def test_the_scan_cap_and_the_entry_and_table_caps_truncate():
    many = [(f"m{i}", "(I)V", 0x10) for i in range(10)]
    image, _table, _where = table_image(many)
    capped = scan.find_tables(image, None, max_bytes=1)
    assert capped.truncated and capped.tables == () and "scan limit" in capped.notes[0]
    few = scan.find_tables(image, None, max_entries=4)
    assert few.truncated and sum(len(t.entries) for t in few.tables) == 4 and "4 entries" in few.notes[0]
    image, _table, _where = table_image(many[:1], trailing=[0, 0, 0])
    one = scan.find_tables(image, None, max_tables=1)
    assert not one.truncated and len(one.tables) == 1


def test_max_tables_truncates():
    rows = []
    image, _t, where = table_image(THREE)
    for index in range(4):
        rows += [where["add"], where["(II)I"], CODE + 0x10, 0, 0, 0]
    data = b"".join(struct.pack("<Q", v) for v in rows)
    regions = [r for r in image.regions if r.name != "data"] + [Region(DATA, data, "data", True, True)]
    result = scan.find_tables(MemoryImage(regions, ptrsize=8), None, max_tables=2)
    assert result.truncated and len(result.tables) == 2 and "2 tables" in result.notes[0]


def test_cancellation_and_progress():
    image, _table, _where = table_image(THREE)
    with pytest.raises(AnalysisCancelled):
        scan.find_tables(image, None, should_cancel=lambda: True)
    messages = []
    scan.find_tables(image, None, progress=messages.append)
    assert messages and messages[0].startswith("Scanning data")
    with pytest.raises(AnalysisCancelled):
        scan.find_registration_records(image, None, [DATA], should_cancel=lambda: True)


def test_windows_do_not_lose_an_entry_on_a_boundary(monkeypatch):
    monkeypatch.setattr(scan, "WINDOW_SLOTS", 8)
    rows = [(f"m{i}", "(I)V", 0x10 * (i + 1)) for i in range(6)]
    for prefix in range(4):
        image, table, _where = table_image(rows, data_prefix=prefix)
        (found,) = scan.find_tables(image, None).tables
        assert found.address == table and len(found.entries) == 6


def test_parse_table_at():
    image, table, _where = table_image(THREE, trailing=[1, 2, 3])
    assert len(scan.parse_table_at(image, table).entries) == 3
    assert len(scan.parse_table_at(image, table, 2).entries) == 2
    assert scan.parse_table_at(image, table, origin="cursor").origin == "cursor"
    with pytest.raises(ParseError, match="entry 3 of 4"):
        scan.parse_table_at(image, table, 4)
    with pytest.raises(ParseError, match="no JNINativeMethod"):
        scan.parse_table_at(image, table + 72)
    with pytest.raises(ParseError, match="pointer-aligned"):
        scan.parse_table_at(image, table + 1)
    with pytest.raises(ParseError, match="invalid entry count"):
        scan.parse_table_at(image, table, 0)
    with pytest.raises(ParseError):
        scan.parse_table_at(image, "x")  # type: ignore[arg-type]
    assert len(scan.parse_table_at(image, table, max_entries=1).entries) == 1


def test_lenient_names_only_at_the_cursor():
    image, table, _where = table_image([("a.b<c>", "(I)V", 0x10), ("ok", "(I)V", 0x20)])
    assert [len(t.entries) for t in scan.find_tables(image, None).tables] == [1]
    lenient = scan.parse_table_at(image, table, lenient=True)
    assert [e.name for e in lenient.entries] == ["a.b<c>", "ok"]


def test_registration_records():
    image, table, where = table_image(THREE, extra_strings=["com/example/Native", "not a class"])
    assert scan.read_class_name(image, where["com/example/Native"]) == "com/example/Native"
    data = struct.pack("<4Q", where["com/example/Native"], table, where["not a class"], table)
    regions = list(image.regions) + [Region(0x8000, data, "records", True, True)]
    image = MemoryImage(regions, ptrsize=8)
    records = scan.find_registration_records(image, None, [table])
    assert [(r.address, r.class_name, r.table) for r in records] == [(0x8000, "com/example/Native", table)]
    assert scan.find_registration_records(image, None, []) == ()
    assert scan.find_registration_records(image, None, [table], max_bytes=8) == ()
    assert scan.read_class_name(image, where["not a class"]) is None
    assert scan.read_class_name(image, 0x99999) is None


def test_overlay_applies_in_the_scan():
    image, table, where = table_image(THREE)
    zeroed = MemoryImage([r if r.name != "data" else Region(r.start, b"\0" * len(r.data), "data", True, True)
                          for r in image.regions], ptrsize=8)
    overlay = RelocOverlay([(table + 8 * i, image.ptr(table + 8 * i)) for i in range(9)], ptrsize=8)
    (found,) = scan.find_tables(zeroed.with_overlay(overlay), None).tables
    assert found.address == table and len(found.entries) == 3


# --------------------------------------------------------------------------- crafted data that reuses pointers

#: Generous CPU-time algorithmic-regression guards (time.process_time), not benchmarks: they catch the per-slot
#: re-decoding these tests guard against (tens of seconds), and load from other processes does not count.
REUSE_SECONDS = 15.0
PERF = bool(os.environ.get("JNI_NATIVES_PERF"))  # opt-in: elapsed-time assertions only run when set


def _reuse_image(slot_values, *, string_at_code=b"", strings=b"", ptrsize=8):
    """Code (with ``string_at_code`` at its start), a strings region at 0x8000 and data slots at 0x100000."""
    fmt = "<" + ("Q" if ptrsize == 8 else "I")
    data = b"".join(struct.pack(fmt, value) for value in slot_values)
    regions = [Region(CODE, string_at_code + b"\0" * 0x100, "code", True, False, True),
               Region(0x8000, strings, "strings"), Region(0x100000, data, "data", True, True)]
    return MemoryImage(regions, ptrsize=ptrsize)


def test_a_pointer_used_in_every_slot_is_decoded_once():
    import time

    # a valid 255-byte method name whose bytes, read as a descriptor, fail only at the end
    text = b"(" + b"I" * 253 + b"Q"
    image = _reuse_image([CODE] * (1 << 17), string_at_code=text + b"\0")
    cache = scan.ScanCache(image)
    start = time.process_time()
    result = scan.find_tables(image, None, cache=cache)
    if PERF:
        assert time.process_time() - start < REUSE_SECONDS
    assert result.tables == () and cache.decoded == len(text)


def test_entries_that_share_strings_share_the_objects():
    name = b"m" * 1000
    signature = b"(" + b"Ljava/lang/String;" * 200 + b")V"
    strings = name + b"\0" + signature + b"\0"
    rows = []
    for index in range(3000):
        rows += [0x8000, 0x8000 + len(name) + 1, CODE + 4 * (index % 64)]
    image = _reuse_image(rows, strings=strings)
    cache = scan.ScanCache(image)
    (table,) = scan.find_tables(image, None, cache=cache).tables
    assert len(table.entries) == 3000 and cache.decoded == len(name) + len(signature)
    first, second = table.entries[0], table.entries[2999]
    assert first.name is second.name and first.signature is second.signature
    assert first.descriptor is second.descriptor and len(first.descriptor.params) == 200


def test_the_decoded_text_is_capped_with_a_note():
    strings = b"".join(bytes([0x61 + i % 26]) * 200 + b"\0" for i in range(40))
    rows = []
    for index in range(40):
        rows += [0x8000 + 201 * index, 0xC000, CODE]
    regions = [Region(CODE, b"\0" * 0x100, "code", True, False, True), Region(0x8000, strings, "strings"),
               Region(0xC000, b"(I)V\0", "sig"),
               Region(0x100000, b"".join(struct.pack("<Q", v) for v in rows), "data", True, True)]
    image = MemoryImage(regions, ptrsize=8)
    cache = scan.ScanCache(image, max_text=2000)
    result = scan.find_tables(image, None, cache=cache)
    assert cache.exhausted and cache.decoded <= 2000
    assert any("string limit" in note for note in result.notes)
    assert 0 < sum(len(t.entries) for t in result.tables) < 40
    assert scan.ScanCache(image).notes == ()


def test_registration_records_read_each_class_pointer_once_and_note_the_limit():
    import time

    image, table, where = table_image(THREE)
    bad_class = b"a" * 4094 + b";"  # a valid-looking name that fails on its last character
    pairs = [0x8000, table] * (1 << 16)
    regions = list(image.regions) + [Region(0x8000, bad_class + b"\0", "strings2"),
                                     Region(0x200000, b"".join(struct.pack("<Q", v) for v in pairs), "rec", True, True)]
    image = MemoryImage(regions, ptrsize=8)
    cache = scan.ScanCache(image)
    start = time.process_time()
    assert scan.find_registration_records(image, [(0x200000, 0x200000 + 16 * (1 << 16))], [table], cache=cache) == ()
    elapsed = time.process_time() - start
    assert cache.decoded == len(bad_class)
    if PERF:
        assert elapsed < REUSE_SECONDS
    notes = []
    assert scan.find_registration_records(image, None, [table], max_bytes=8, notes=notes) == ()
    assert len(notes) == 1 and "stopped after" in notes[0]
    with pytest.raises(AnalysisCancelled):
        calls = []
        scan.find_registration_records(image, None, [table], should_cancel=lambda: calls.append(1) or len(calls) > 3)


def test_registration_records_keep_one_record_per_target():
    """A region of the same [class name][table] pair over and over gives one record per table, not one per pair
    (only the first, at the lowest address, is ever used)."""
    image, table, where = table_image(THREE, extra_strings=["a/B", "c/D", "not a class"])
    pairs = [where["a/B"], table] * 4096 + [where["c/D"], table + 24] * 4096 + [where["a/B"], table + 48]
    regions = list(image.regions) + [Region(0x200000, b"".join(struct.pack("<Q", v) for v in pairs), "rec", True,
                                            True)]
    image = MemoryImage(regions, ptrsize=8)
    targets = [table, table + 24, table + 48]
    records = scan.find_registration_records(image, None, targets)
    assert len(records) <= len(targets)
    assert [(r.address, r.class_name, r.table) for r in records] == [
        (0x200000, "a/B", table), (0x200000 + 16 * 4096, "c/D", table + 24), (0x200000 + 32 * 4096, "a/B", table + 48)]
    # a pair whose class name is not valid does not use up its target
    bad = [where["not a class"], table, where["a/B"], table]
    image = MemoryImage(list(image.regions[:3]) + [Region(0x300000, b"".join(struct.pack("<Q", v) for v in bad),
                                                          "rec", True, True)], ptrsize=8)
    assert [(r.address, r.class_name) for r in scan.find_registration_records(image, None, [table])] == [
        (0x300010, "a/B")]


def test_cancellation_is_polled_inside_a_window():
    image = _reuse_image([CODE] * 5000, string_at_code=b"(I)V\0")
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(AnalysisCancelled):
        scan.find_tables(image, None, should_cancel=cancel)
    assert len(calls) == 3  # the window start, then every CANCEL_SLOTS slots


def test_read_helpers_without_a_cache_and_signature_first_bytes():
    image, table, where = table_image(THREE + [("fast", "!(I)V", 0x40)], extra_strings=["a/B", ""])
    assert scan.read_entry(image, table).name == "add" and scan.read_class_name(image, where["a/B"]) == "a/B"
    cache = scan.ScanCache(image)
    assert cache.signature(where["!(I)V"])[1].fast and cache.signature(where["add"]) is None
    assert cache.name(where[""]) is None and cache.class_name(where[""]) is None
    assert cache.name(0x99999) is None and cache.signature(0x99999) is None and cache.class_name(0x99999) is None
    assert cache.entry(-8) is None and cache.entry(-8) is None


class _CountingImage:
    """An image whose strings are all ``abcd``; counts the reads."""

    def __init__(self) -> None:
        self.reads = 0

    def cstring(self, addr, limit):
        self.reads += 1
        return b"abcd"


def test_strings_are_not_read_after_the_text_limit():
    image = _CountingImage()
    cache = scan.ScanCache(image, max_text=6)  # type: ignore[arg-type]
    assert cache.text(0x10) == ("abcd", 4) and image.reads == 1
    assert cache.text(0x20) is None and cache.exhausted and image.reads == 2
    for addr in range(0x30, 0x30 + 100):
        assert cache.text(addr) is None
    assert image.reads == 2 and cache.notes
    assert cache.text(0x10) == ("abcd", 4)  # what was decoded before the limit stays valid


def test_function_pointers_between_two_code_regions_are_rejected():
    """The inline range check and the interval check agree: a pointer into the data between two executable
    regions is not code."""
    image, table, _where = table_image(THREE + [("ok", "(I)V", DATA - CODE)])
    assert [len(t.entries) for t in scan.find_tables(image, None).tables] == [3]
    high = Region(0x7000000, b"\0" * 64, "high", True, False, True)
    wide = MemoryImage(list(image.regions) + [high], ptrsize=8)
    (found,) = scan.find_tables(wide, None).tables
    assert found.address == table and len(found.entries) == 3
    image, table, _where = table_image(THREE[:1] + [("hi", "(I)V", 0x7000010 - CODE)])
    wide = MemoryImage(list(image.regions) + [high], ptrsize=8)
    (found,) = scan.find_tables(wide, None).tables
    assert [e.function for e in found.entries] == [CODE + 0x10, 0x7000010]
