"""Packed relocation decoders and the overlay builder.

The golden vectors are the relocation tables of the fixture libraries in
``tests/data`` (built by ``tests/data/src/build.sh``), copied as hex.  The
expected relocation lists are what llvm-readelf 21 (``llvm-readelf -r``), an
independent decoder, prints for those files; they are not produced by this
plugin or by the encoders in ``tests/elfgen.py``.
"""

from __future__ import annotations

import itertools
import os
import random

import pytest

import elfgen
from jni_natives.core import elf, relocs
from jni_natives.core.errors import AnalysisCancelled, LimitError, ParseError
from jni_natives.core.memory import MemoryImage, Region
from jni_natives.core.model import Reloc

# aarch64, DT_ANDROID_RELA, 39 bytes (a64_aps2.so)
A64_APS2 = bytes.fromhex("415053320900010ba8890283088e06080b08830821d58201b1fd7eb27fa98301aafd7e6fef8201")
A64_EXPECTED = [(0x84A8 + 8 * i, 1027, 0, a) for i, a in
                enumerate([0x30E, 0x32F, 0x4484, 0x335, 0x2E7, 0x4490, 0x33A, 0x329, 0x4498])]
# x86-64, DT_ANDROID_RELA, 37 bytes (x64_aps2.so)
X64_APS2 = bytes.fromhex("415053320900010b908902088c06080b080821b38201d3fd7eb27f8b8301c8fd7e6fd98201")
X64_EXPECTED = [(0x8490 + 8 * i, 8, 0, a) for i, a in
                enumerate([0x30C, 0x32D, 0x4460, 0x333, 0x2E5, 0x4470, 0x338, 0x327, 0x4480])]
# armv7, DT_ANDROID_REL, 16 bytes (arm_aps2.so)
ARM_APS2 = bytes.fromhex("4150533209000103a0c7001708030417")
ARM_EXPECTED = [(0x23A0 + 4 * i, 23, 0, 0) for i in range(9)]
# aarch64, DT_ANDROID_RELR, 16 bytes (a64_androidrelr.so): 0x8490 and the bitmap 0x1ff
A64_RELR = bytes.fromhex("9084000000000000ff01000000000000")
A64_RELR_EXPECTED = [0x8490 + 8 * i for i in range(9)]


def _tuples(items):
    return [(r.offset, r.rtype, r.sym, r.addend) for r in items]


@pytest.mark.parametrize("blob, rela, is64, expected", [(A64_APS2, True, True, A64_EXPECTED),
                                                        (X64_APS2, True, True, X64_EXPECTED),
                                                        (ARM_APS2, False, False, ARM_EXPECTED)])
def test_golden_aps2_vectors(blob, rela, is64, expected):
    assert _tuples(relocs.decode_aps2(blob, rela, is64)) == expected


def test_golden_relr_vector():
    assert list(relocs.decode_relr(A64_RELR, 8)) == A64_RELR_EXPECTED


FLAG_SETS = [flags for flags in range(16)]


@pytest.mark.parametrize("flags", FLAG_SETS)
@pytest.mark.parametrize("rela, is64", [(True, True), (False, True), (True, False), (False, False)])
def test_round_trip_for_every_group_flag_combination(flags, rela, is64):
    rng = random.Random(flags * 4 + rela * 2 + is64)
    word = 8 if is64 else 4
    group = []
    offset = 0x1000
    addend = rng.randrange(-0x1000, 0x1000)
    for index in range(5):
        offset += word if flags & 2 else rng.randrange(-64, 512) * word
        sym = 0 if flags & 1 else rng.randrange(0, 4)
        add = addend if flags & 4 else rng.randrange(-0x100000, 0x100000)
        group.append((offset, 23 if not is64 else 1027, sym, add if rela and flags & 8 else 0))
    if not rela and flags & 8:  # a REL table cannot carry addends at all (bionic refuses the group)
        blob = elfgen.encode_aps2(group, True, is64, [(5, flags)], initial=0x1000)
        with pytest.raises(ParseError, match="REL table"):
            list(relocs.decode_aps2(blob, False, is64))
        return
    blob = elfgen.encode_aps2(group, rela, is64, [(5, flags)], initial=0x1000)
    decoded = _tuples(relocs.decode_aps2(blob, rela, is64))
    expected = [(o & ((1 << (8 * word)) - 1), t, s, a if rela and flags & 8 else 0) for o, t, s, a in group]
    assert decoded == expected


def test_addend_resets_in_a_group_without_addends_and_negative_deltas_work():
    items = [(0x2000, 1027, 0, 0x50), (0x1FF8, 1027, 0, 0x40), (0x1000, 1027, 0, 0), (0x0FF8, 1027, 0, 0x10)]
    blob = elfgen.encode_aps2(items, True, True, [(2, 8), (1, 0), (1, 8)])
    assert _tuples(relocs.decode_aps2(blob, True, True)) == items


def test_offsets_wrap_to_the_word_size():
    blob = b"APS2" + elfgen.sleb(1) + elfgen.sleb(-4) + elfgen.sleb(1) + elfgen.sleb(1) + elfgen.sleb(23) + \
        elfgen.sleb(0)
    assert _tuples(relocs.decode_aps2(blob, False, False)) == [(0xFFFFFFFC, 23, 0, 0)]
    big_info = b"APS2" + elfgen.sleb(1) + elfgen.sleb(8) + elfgen.sleb(1) + elfgen.sleb(1) + \
        elfgen.sleb((5 << 32) | 257) + elfgen.sleb(0)
    assert _tuples(relocs.decode_aps2(big_info, False, True)) == [(8, 257, 5, 0)]


@pytest.mark.parametrize("blob, message", [
    (b"APS", "not an APS2"),
    (b"APS3" + b"\0" * 4, "not an APS2"),
    (b"APS2" + elfgen.sleb(-1) + b"\0", "negative relocation count"),
    (b"APS2" + elfgen.sleb(2) + elfgen.sleb(0) + elfgen.sleb(3) + elfgen.sleb(0), "only 2 remain"),
    (b"APS2" + elfgen.sleb(2) + elfgen.sleb(0) + elfgen.sleb(0) + elfgen.sleb(0), "group of size 0"),
    (b"APS2" + elfgen.sleb(1) + elfgen.sleb(0) + elfgen.sleb(1) + elfgen.sleb(16), "unknown group flags"),
    (b"APS2" + elfgen.sleb(1) + elfgen.sleb(0) + elfgen.sleb(1) + elfgen.sleb(12) + elfgen.sleb(4),
     "an addend in a REL table"),
    (b"APS2" + elfgen.sleb(3) + elfgen.sleb(0) + elfgen.sleb(1) + elfgen.sleb(0) + elfgen.sleb(8), "truncated"),
])
def test_bad_aps2_blobs(blob, message):
    with pytest.raises(ParseError, match=message):
        list(relocs.decode_aps2(blob, False, True))


def test_aps2_count_limit_is_checked_before_decoding():
    blob = b"APS2" + elfgen.sleb(2 ** 31) + elfgen.sleb(0)
    with pytest.raises(LimitError):
        list(relocs.decode_aps2(blob, True, True))
    with pytest.raises(LimitError):
        list(relocs.decode_aps2(A64_APS2, True, True, limit=8))
    with pytest.raises(ValueError):
        list(relocs.decode_aps2(A64_APS2, True, True, limit=-1))


def test_a_group_that_reads_nothing_per_relocation_cannot_run_away():
    # every field grouped: zero bytes per relocation, so only the count bounds the work
    blob = b"APS2" + elfgen.sleb(2 ** 40) + elfgen.sleb(0) + elfgen.sleb(2 ** 40) + elfgen.sleb(3) + \
        elfgen.sleb(8) + elfgen.sleb(1027)
    with pytest.raises(LimitError):
        list(relocs.decode_aps2(blob, True, True))
    small = b"APS2" + elfgen.sleb(1000) + elfgen.sleb(0) + elfgen.sleb(1000) + elfgen.sleb(3) + \
        elfgen.sleb(8) + elfgen.sleb(1027)
    assert len(list(relocs.decode_aps2(small, True, True))) == 1000


@pytest.mark.parametrize("ptrsize, big", [(8, False), (4, False), (8, True), (4, True)])
def test_relr_round_trip(ptrsize, big):
    rng = random.Random(ptrsize * 2 + big)
    addresses = sorted({0x10000 + ptrsize * rng.randrange(0, 400) for _ in range(150)})
    blob = elfgen.encode_relr(addresses, ptrsize, big)
    assert list(relocs.decode_relr(blob, ptrsize, big)) == addresses


def test_relr_errors_and_limits():
    with pytest.raises(ParseError, match="bitmap before"):
        relocs.decode_relr(bytes.fromhex("ff01000000000000"), 8)
    with pytest.raises(ParseError, match="whole number"):
        relocs.decode_relr(b"\0" * 7, 8)
    with pytest.raises(LimitError):
        relocs.decode_relr(A64_RELR, 8, limit=4)
    with pytest.raises(LimitError):
        relocs.decode_relr(bytes.fromhex("9084000000000000"), 8, limit=0)
    with pytest.raises(ParseError, match="address space"):
        relocs.decode_relr(bytes.fromhex("f8ffffff") + bytes.fromhex("ffffffff"), 4)
    with pytest.raises(ValueError):
        relocs.decode_relr(b"", 2)
    assert list(relocs.decode_relr(b"", 8)) == []


def test_plain_tables_decode():
    items = [(0x10, 1027, 0, 0x20), (0x18, 257, 3, -8)]
    blob = b"".join(elfgen._plain(item, True, True, "<") for item in items)
    assert _tuples(relocs.decode_rel_table(blob, True, True)) == items
    rel = b"".join(elfgen._plain(item, False, False, ">") for item in [(0x10, 23, 0, 0), (0x14, 2, 1, 0)])
    assert _tuples(relocs.decode_rel_table(rel, False, False, True)) == [(0x10, 23, 0, 0), (0x14, 2, 1, 0)]
    with pytest.raises(ParseError):
        list(relocs.decode_rel_table(b"\0" * 23, True, True))
    with pytest.raises(LimitError):
        list(relocs.decode_rel_table(blob, True, True, limit=1))


@pytest.mark.parametrize("machine, is64, kinds", [
    (183, True, ({1027}, {257})), (62, True, ({8}, {1})), (40, False, ({23}, {2})), (3, False, ({8}, {1})),
    (243, True, ({3}, {2})), (243, False, ({3}, {1})), (8, False, (set(), set())),
])
def test_reloc_kinds(machine, is64, kinds):
    relative, absolute = relocs.reloc_kinds(machine, is64)
    assert (set(relative), set(absolute)) == kinds


def _overlay(lib, delta=0, applied=False, plain=False, **kwargs):
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read, delta)
    if applied:  # the view already holds the relocated values
        expected, _summary = relocs.overlay_for_elf(info, lib.read, image, delta, plain=True)
        regions = []
        for region in image.regions:
            data = bytearray(region.data)
            for addr in range(region.start, region.end - lib.ptrsize + 1, lib.ptrsize):
                value = image.with_overlay(expected).ptr(addr)
                data[addr - region.start:addr - region.start + lib.ptrsize] = value.to_bytes(
                    lib.ptrsize, "big" if lib.big_endian else "little")
            regions.append(Region(region.start, bytes(data), "", region.readable, region.writable,
                                  region.executable))
        image = MemoryImage(regions, ptrsize=image.ptrsize, big_endian=image.big_endian, thumb=image.thumb)
    overlay, summary = relocs.overlay_for_elf(info, lib.read, image, delta, plain=plain, **kwargs)
    return image, overlay, summary


def test_overlay_for_explicit_addends_supplies_the_values():
    lib = elfgen.make_library(packing="aps2-rela")
    image, overlay, summary = _overlay(lib)
    (source,) = summary.sources
    assert source.kind == "APS2 RELA" and source.overlaid == 9 and not source.applied_by_view
    assert "9 of 9 sampled slots differ" in source.note
    assert image.with_overlay(overlay).ptr(lib.table + 16) == lib.functions[0]


def test_overlay_is_disabled_when_the_view_already_applied_the_relocations():
    for packing, delta in (("aps2-rela", 0), ("relr", 0x40000), ("aps2-rela", 0x40000)):
        lib = elfgen.make_library(packing=packing)
        _image, overlay, summary = _overlay(lib, delta, applied=True)
        assert len(overlay) == 0, packing
        assert summary.sources[0].applied_by_view and summary.sources[0].note.startswith("already applied")


def test_implicit_addends_are_in_place_at_the_link_base_and_rebased_otherwise():
    lib = elfgen.make_library(packing="relr")
    _image, overlay, summary = _overlay(lib)
    assert len(overlay) == 0 and summary.sources[0].note == "in place at the link base"
    image, overlay, summary = _overlay(lib, 0x30000)
    assert summary.sources[0].overlaid == 9 and summary.delta == 0x30000
    assert image.with_overlay(overlay).ptr(lib.table + 0x30000 + 16) == lib.functions[0] + 0x30000


def test_negative_rebase_delta():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read, -0x1000)  # the read-only segment falls below 0 and is dropped
    assert len(image.dropped) == 1
    overlay, summary = relocs.overlay_for_elf(info, lib.read, image, -0x1000)
    assert summary.sources[0].overlaid == 9 and summary.delta == -0x1000
    assert image.with_overlay(overlay).ptr(lib.table - 0x1000 + 16) == lib.functions[0] - 0x1000


def test_absolute_relocations_and_undefined_symbols():
    for packing in ("aps2-rela", "aps2-rel", "rela", "rel"):
        lib = elfgen.make_library(packing=packing, abs_symbol=True, undefined_symbol=True,
                                  is64=packing.endswith("a"), machine=183 if packing.endswith("a") else 40)
        image, overlay, summary = _overlay(lib, 0x2000, plain=True)
        assert "undefined symbol x1" in summary.sources[0].note
        assert image.with_overlay(overlay).ptr(lib.table + 0x2000 + 2 * lib.ptrsize) == lib.functions[0] + 0x2000


def test_unknown_types_and_slots_outside_the_image_are_counted():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    blob = elfgen.encode_aps2([(lib.table, 1027, 0, 5), (lib.table + 8, 1025, 0, 0), (0x900000, 1027, 0, 1),
                               (lib.table + 3, 1027, 0, 1)], True)
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None,
                                            lambda a: None, image, 0)
    source = summary.sources[0]
    assert source.skipped == 3 and "type 1025 x1" in source.note and "outside the image x1" in source.note
    assert "misaligned x1" in source.note and "not sampled" in source.note and len(overlay) == 1


def test_corrupt_blobs_unknown_machines_and_plain_tables():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    bad = elf.PackedBlob("APS2 RELA", 0, b"APS2" + elfgen.sleb(5))
    overlay, summary = relocs.build_overlay(info, [bad, elf.PackedBlob("RELA", 0, b"\0" * 48, 24)],
                                            lambda a: None, lambda a: None, image, 0)
    assert not overlay and "not decoded" in summary.sources[0].note and summary.notes
    assert summary.sources[1].note == "left to the view's loader" and summary.sources[1].count == 2
    empty = elf.PackedBlob("RELR", 0, b"")
    _overlay_obj, summary = relocs.build_overlay(info, [empty], lambda a: None, lambda a: None, image, 0)
    assert summary.sources[0].note == "no usable slots"
    odd = elf.ElfInfo(True, False, 8, 3, info.loads, info.dynamic, info.file_size)
    overlay, summary = relocs.build_overlay(odd, [elf.PackedBlob("RELR", 0, A64_RELR)], lambda a: None,
                                            lambda a: None, image, 0)
    assert not overlay and "no relocation support" in summary.notes[0]
    assert summary.sources[0].note == "not decoded (unknown machine)"


def test_blob_notes_reach_the_summary_and_cancellation_is_polled():
    lib = elfgen.make_library(extra_dynamic=[(elfgen.DT_RELR, 0x100)])
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    _overlay_obj, summary = relocs.overlay_for_elf(info, lib.read, image, 0)
    assert any("without DT_RELRSZ" in note for note in summary.notes)
    many = [(lib.table + 8 * i, 1027, 0, i) for i in range(70000)]
    blob = elfgen.encode_aps2(many, True, True, [(70000, 1 | 2 | 8)], initial=lib.table - 8)
    with pytest.raises(AnalysisCancelled):
        relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None, lambda a: None, image,
                             0, should_cancel=lambda: True)


def test_overlay_for_elf_handles_unreadable_file_reads():
    lib = elfgen.make_library(packing="relr")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read, 0x1000)

    def failing(offset, size):
        if offset >= 0x2000:
            raise OSError("gone")
        return lib.data[offset:offset + size]

    overlay, summary = relocs.overlay_for_elf(info, failing, image, 0x1000)
    assert summary.sources[0].overlaid == 9 and "not sampled" in summary.sources[0].note
    overlay, summary = relocs.overlay_for_elf(info, lambda o, s: lib.data[o:o + s][:1], image, 0x1000)
    assert not overlay and summary.sources == () and any("short read" in note for note in summary.notes)


def test_reloc_values_are_tuples_of_ints():
    item = Reloc(1, 2, 3, -4)
    assert (item.offset, item.rtype, item.sym, item.addend) == (1, 2, 3, -4)
    assert list(itertools.islice(relocs.decode_aps2(A64_APS2, True, True), 1))[0].addend == 0x30E


# --------------------------------------------------------------------------- plain tables, stretches, caps

#: A CPU-time algorithmic-regression guard (time.process_time), not a benchmark: it catches the per-relocation
#: super-linear running time these tests guard against, and load from other processes does not count against it.
LOOSE_SECONDS = 15.0
PERF = bool(os.environ.get("JNI_NATIVES_PERF"))  # opt-in: elapsed-time assertions only run when set


def test_a_rel_group_with_addends_is_refused():
    blob = (b"APS2" + elfgen.sleb(2) + elfgen.sleb(0x1000) + elfgen.sleb(2) + elfgen.sleb(9) + elfgen.sleb(23) +
            elfgen.sleb(4) + elfgen.sleb(0x55) + elfgen.sleb(4) + elfgen.sleb(0x66))
    with pytest.raises(ParseError, match="an addend in a REL table"):
        list(relocs.decode_aps2(blob, False, False))
    assert [r.offset for r in relocs.decode_aps2(blob, True, False)] == [0x1004, 0x1008]


@pytest.mark.parametrize("packing, kind", [("rela", "RELA"), ("rel", "REL")])
def test_plain_tables_are_left_to_the_loader_unless_asked(packing, kind):
    lib = elfgen.make_library(packing=packing, is64=packing == "rela", machine=183 if packing == "rela" else 40)
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    overlay, summary = relocs.overlay_for_elf(info, lib.read, image, 0x1000, plain=False)
    assert len(overlay) == 0 and [(s.kind, s.note) for s in summary.sources] == [(kind, "left to the view's loader")]
    assert summary.sources[0].count == 9
    overlay, summary = relocs.overlay_for_elf(info, lib.read, image, 0, plain=True)
    assert summary.sources[0].note.startswith(("overlay used", "in place"))


def _crafted_aps2_library(groups_blob: bytes):
    """The aps2-rela library with its packed relocations replaced in place by ``groups_blob``."""
    lib = elfgen.make_library(packing="aps2-rela")
    at = lib.data.index(lib.blob)
    assert len(groups_blob) <= len(lib.blob)
    data = lib.data[:at] + groups_blob + lib.data[at + len(groups_blob):]
    return lib, data


def test_four_million_relocations_of_one_slot_cost_one_step():
    import time
    import tracemalloc

    count = relocs.DEFAULT_LIMIT
    # every field grouped and an offset delta of 0: zero bytes per relocation, one slot relocated 4M times
    blob = b"APS2" + elfgen.sleb(count) + elfgen.sleb(0) + elfgen.sleb(count) + elfgen.sleb(15) + \
        elfgen.sleb(0) + elfgen.sleb(1027) + elfgen.sleb(0x4400)
    lib, data = _crafted_aps2_library(blob)
    read = lambda offset, size: data[offset:offset + size]  # noqa: E731
    info = elf.parse_elf(read, len(data))
    image = elf.map_image(info, read)
    tracemalloc.start()
    start = time.process_time()
    try:
        overlay, summary = relocs.overlay_for_elf(info, read, image, 0)
        elapsed = time.process_time() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 << 20, (elapsed, peak)
    if PERF:
        assert elapsed < LOOSE_SECONDS, (elapsed, peak)
    (source,) = summary.sources
    assert source.count == count and source.overlaid == 1 and source.skipped == count - 1
    assert f"repeated slot x{count - 1}" in source.note and len(overlay) == 1


def test_stretches_outside_the_image_are_counted_not_walked():
    import time

    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    count = relocs.DEFAULT_LIMIT - 1
    blob = b"APS2" + elfgen.sleb(count) + elfgen.sleb(0x7000000000) + elfgen.sleb(count) + elfgen.sleb(15) + \
        elfgen.sleb(8) + elfgen.sleb(1027) + elfgen.sleb(1)
    start = time.process_time()
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None,
                                            lambda a: None, image, 0)
    if PERF:
        assert time.process_time() - start < LOOSE_SECONDS
    assert not overlay and summary.sources[0].note == f"no usable slots; skipped outside the image x{count}"


@pytest.mark.parametrize("step", [8, -8, 24, 4])
def test_a_stretch_across_regions_matches_one_relocation_at_a_time(step):
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    start = image.regions[1].start - 40 * 8 if step > 0 else image.regions[2].end + 16
    items = [(start + i * step, 1027, 0, 0x1000) for i in range(300)]
    single = elfgen.encode_aps2(items, True)
    grouped = b"APS2" + elfgen.sleb(300) + elfgen.sleb(start - step) + elfgen.sleb(300) + elfgen.sleb(15) + \
        elfgen.sleb(step) + elfgen.sleb(1027) + elfgen.sleb(0x1000)
    results = []
    for blob in (single, grouped):
        overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None,
                                                lambda a: None, image, 0)
        covered = {a for a in range(0, 0x20000, 4) if overlay.covers(a)}
        results.append((covered, summary.sources[0].skipped, summary.sources[0].note))
    assert results[0] == results[1] and results[0][0]


def test_a_stretch_that_wraps_around_the_address_space():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    blob = b"APS2" + elfgen.sleb(10) + elfgen.sleb(-0x18) + elfgen.sleb(10) + elfgen.sleb(15) + elfgen.sleb(8) + \
        elfgen.sleb(1027) + elfgen.sleb(0x77)
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None,
                                            lambda a: None, image, 0)
    # -0x10 and -0x8 are outside the image; 0x0 to 0x38 wrap into the read-only segment
    assert [a for a in range(0, 0x100, 8) if overlay.covers(a)] == list(range(0, 0x40, 8))
    assert summary.sources[0].note.endswith("skipped outside the image x2")


def test_symbol_values_are_read_once_and_capped(monkeypatch):
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    items = [(8 * i, 257, 1, 0) for i in range(1, 50)]
    blob = elfgen.encode_aps2(items, True)
    asked = []

    def symbol(index):
        asked.append(index)
        return 0x5000

    overlay, _summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None,
                                             lambda a: None, image, 0, symbol_cb=symbol)
    assert asked == [1] and len(overlay) == 49
    monkeypatch.setattr(relocs, "MAX_SYMBOLS", 2)
    items = [(8 * i, 257, i, 0) for i in range(1, 6)]
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, elfgen.encode_aps2(items, True))],
                                            lambda a: None, lambda a: None, image, 0, symbol_cb=lambda i: 0x5000)
    assert len(overlay) == 2 and "more than 2 dynamic symbols; 3 relocations" in summary.notes[0]


def test_a_slot_relocated_twice_counts_once():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    items = [(0x10, 1027, 0, 1), (0x18, 1027, 0, 2), (0x10, 1027, 0, 3), (0x20, 257, 1, 0), (0x20, 257, 1, 0)]
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, elfgen.encode_aps2(items, True))],
                                            lambda a: None, lambda a: None, image, 0, symbol_cb=lambda i: 0x5000)
    assert len(overlay) == 3 and image.with_overlay(overlay).ptr(0x10) == 1
    assert summary.sources[0].note.endswith("skipped repeated slot x2")


def test_the_same_table_under_two_tags_is_decoded_once():
    lib = elfgen.make_library(packing="relr")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read, 0x1000)
    blob = elf.PackedBlob("RELR", 0x100, A64_RELR, 8)
    twin = elf.PackedBlob("Android RELR", 0x100, A64_RELR, 8)
    _overlay_obj, summary = relocs.build_overlay(info, [blob, twin], lambda a: None, lambda a: None, image, 0x1000)
    assert summary.sources[1].note == "the same table as RELR; not decoded again"


def test_packed_blobs_read_a_shared_range_once():
    lib = elfgen.make_library(packing="relr")
    info = elf.parse_elf(lib.read, len(lib.data))
    relr = info.dynamic[elf.DT["RELR"]]
    size = info.dynamic[elf.DT["RELRSZ"]]
    dynamic = dict(info.dynamic)
    dynamic.update({elf.DT["ANDROID_RELR"]: relr, elf.DT["ANDROID_RELRSZ"]: size})
    both = elf.ElfInfo(info.is64, info.big_endian, info.machine, 3, info.loads, dynamic, info.file_size)
    reads = []

    def read(offset, length):
        reads.append((offset, length))
        return lib.data[offset:offset + length]

    blobs, _notes = elf.packed_blobs(both, read)
    assert [b.kind for b in blobs][:2] == ["RELR", "Android RELR"] and blobs[0].data == blobs[1].data
    assert reads.count(reads[0]) == 1
    image = elf.map_image(both, lib.read, 0x1000)
    _overlay_obj, summary = relocs.build_overlay(both, blobs, lambda a: None, lambda a: None, image, 0x1000)
    assert summary.sources[0].overlaid == 9 and summary.sources[1].note == "the same table as RELR; not decoded again"


def test_sparse_relr_bitmaps_and_lazy_decoding():
    import time

    words = [0x1000] + [(1 << 63) | 1] * 200_000
    blob = b"".join(w.to_bytes(8, "little") for w in words)
    start = time.process_time()
    addresses = relocs.decode_relr(blob, 8)
    if PERF:
        assert time.process_time() - start < LOOSE_SECONDS
    assert len(addresses) == 200_001 and addresses[1] == 0x1008 + 62 * 8
    assert addresses[-1] == 0x1008 + 199_999 * 63 * 8 + 62 * 8
    lib = elfgen.make_library(packing="relr")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read, 0x1000)
    dense = elfgen.encode_relr([8 * i for i in range(3000)], 8)
    asked = []
    with pytest.raises(AnalysisCancelled):
        relocs.build_overlay(info, [elf.PackedBlob("RELR", 0, dense)], lambda a: None, lambda a: None, image,
                             0x1000, should_cancel=lambda: asked.append(1) or True)
    assert asked == [1]  # the first check comes after CANCEL_STEP relocations, before the rest are decoded


def test_dynsym_count_is_read_once_per_overlay():
    lib = elfgen.make_library(packing="aps2-rela", abs_symbol=True)
    info = elf.parse_elf(lib.read, len(lib.data))
    assert elf.dynsym_count(info, lib.read) == 3
    assert elf.dynsym_value(info, lib.read, 1, nchain=None) == lib.symbol_value
    assert elf.dynsym_value(info, lib.read, 1, nchain=1) is None
    hash_at = elf.vaddr_to_offset(info, info.dynamic[elf.DT["HASH"]], 8)
    hash_reads = []

    def read(offset, size):
        if offset == hash_at:
            hash_reads.append(size)
        return lib.data[offset:offset + size]

    image = elf.map_image(info, read)
    _overlay_obj, summary = relocs.overlay_for_elf(info, read, image, 0)
    assert len(hash_reads) == 1 and summary.sources[0].overlaid == 9
    nothing = elf.ElfInfo(True, False, 183, 3, info.loads, {}, info.file_size)
    assert elf.dynsym_count(nothing, lib.read) is None
    moved = dict(info.dynamic)
    moved[elf.DT["HASH"]] = 0x7000000
    assert elf.dynsym_count(elf.ElfInfo(True, False, 183, 3, info.loads, moved, info.file_size), lib.read) is None
    assert elf.dynsym_count(info, lambda o, s: b"") == 0


def test_a_source_is_walked_up_to_its_budget(monkeypatch):
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    monkeypatch.setattr(relocs, "BUDGET_SLACK", 0)
    budget = relocs.BUDGET_FACTOR * image.slot_count
    # one relocation per group: every relocation is walked, the walk stops at the budget and keeps what it read
    singles = elfgen.encode_aps2([(8 * (i % 64), 1027, 0, i) for i in range(budget + 50)], True)
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, singles)], lambda a: None,
                                            lambda a: None, image, 0)
    note = summary.sources[0].note
    assert note.endswith(f"; read up to {budget} relocations (4 per pointer slot of the image)") and len(overlay) == 64
    assert summary.sources[0].count == budget
    # a stretch that wraps around the address space (no loader could apply it) is walked, up to the budget
    wrap = b"APS2" + elfgen.sleb(3 * budget) + elfgen.sleb(0) + elfgen.sleb(3 * budget) + elfgen.sleb(15) + \
        elfgen.sleb(-(1 << 62)) + elfgen.sleb(1027) + elfgen.sleb(1)
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, wrap)], lambda a: None,
                                            lambda a: None, image, 0)
    assert summary.sources[0].note.endswith(f"read up to {budget} relocations (4 per pointer slot of the image)")
    assert len(overlay) == 1  # 0 and 2**63 alternate... only slot 0 is in the image


def test_cancellation_is_polled_inside_a_stretch():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    # a step of one byte walks every byte of the image (more than CANCEL_STEP of them)
    blob = b"APS2" + elfgen.sleb(0x6000) + elfgen.sleb(-1) + elfgen.sleb(0x6000) + elfgen.sleb(15) + elfgen.sleb(1) + \
        elfgen.sleb(1027) + elfgen.sleb(1)
    with pytest.raises(AnalysisCancelled):
        relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None, lambda a: None, image, 0,
                             should_cancel=lambda: True)


# --------------------------------------------------------------------------- stretches that miss the image, RELR words


def _missing_stretches(groups: int, start: int = 0x400000000000, delta: int = 8) -> bytes:
    """``groups`` stretches of two relocations (offset delta and info grouped, no addend), all outside any image."""
    group = elfgen.sleb(2) + elfgen.sleb(3) + elfgen.sleb(delta) + elfgen.sleb(1027)
    return b"APS2" + elfgen.sleb(2 * groups) + elfgen.sleb(start) + group * groups


def test_stretches_outside_the_image_are_polled_for_cancellation():
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    groups = 3 * relocs.CANCEL_STEP
    blob = elf.PackedBlob("APS2 RELA", 0, _missing_stretches(groups))
    with pytest.raises(AnalysisCancelled):
        relocs.build_overlay(info, [blob], lambda a: None, lambda a: None, image, 0, should_cancel=lambda: True)
    polls = []
    overlay, summary = relocs.build_overlay(info, [blob], lambda a: None, lambda a: None, image, 0,
                                            should_cancel=lambda: polls.append(1) and False)
    assert not overlay and summary.sources[0].note == f"no usable slots; skipped outside the image x{2 * groups}"
    assert len(polls) >= groups // relocs.CANCEL_STEP


def _many_regions(count: int, gap: int = 0x1000, base: int = 0x100000, size: int = 8):
    return MemoryImage([Region(base + gap * i, b"\0" * size, "", True, True) for i in range(count)], ptrsize=8)


def test_many_regions_and_stretches_that_miss_them_bound_the_span_checks(monkeypatch):
    """Thousands of PT_LOAD regions: a stretch looks only at the regions between its ends (two binary searches),
    and at no more of them than it has relocations, so a source costs about its relocation count."""
    regions = 4000
    image = _many_regions(regions)
    info = elf.ElfInfo(True, False, 183, 3, (), {}, 0)
    low = 0x100000 - 0x10  # below the first region
    jump = 0x1000 * regions + 0x100  # past the last one
    pairs = 2000
    # each pair of groups: two relocations past the image, then two at its ends (the second window spans every region)
    there = elfgen.sleb(2) + elfgen.sleb(3) + elfgen.sleb(jump) + elfgen.sleb(1027)
    back = elfgen.sleb(2) + elfgen.sleb(3) + elfgen.sleb(-jump) + elfgen.sleb(1027)
    blob = b"APS2" + elfgen.sleb(4 * pairs) + elfgen.sleb(low) + (there + back) * pairs
    real = relocs._visits
    costs = []

    def counting(*args):
        visits, cost = real(*args)
        costs.append(cost)
        return visits, cost

    monkeypatch.setattr(relocs, "_visits", counting)
    polls = []
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None,
                                            lambda a: None, image, 0, should_cancel=lambda: polls.append(1) and False)
    assert not overlay and summary.sources[0].note == f"no usable slots; skipped outside the image x{4 * pairs}"
    assert len(costs) == 2 * pairs and sum(costs) <= 3 * len(costs)  # never one check per region
    assert len(polls) >= len(costs) // relocs.CANCEL_STEP


@pytest.mark.parametrize("step, repeat", [(0x700, 5), (-0x700, 5), (0x100, 64), (-0x100, 64), (0x80, 200),
                                          (0x108, 40), (0x700, 1000)])
def test_a_stretch_over_many_regions_matches_one_relocation_at_a_time(step, repeat):
    """Both ways a stretch is matched with the regions (per region, or per relocation when it has fewer
    relocations than the regions it spans) agree with decoding every relocation on its own."""
    image = _many_regions(64, gap=0x100, base=0x10000, size=16)
    info = elf.ElfInfo(True, False, 183, 3, (), {}, 0)
    start = 0x10000 if step > 0 else 0x10000 + 0x100 * 63 + 8
    items = [(start + i * step, 1027, 0, 0x1000) for i in range(repeat)]
    single = elfgen.encode_aps2(items, True)
    grouped = b"APS2" + elfgen.sleb(repeat) + elfgen.sleb(start - step) + elfgen.sleb(repeat) + elfgen.sleb(15) + \
        elfgen.sleb(step) + elfgen.sleb(1027) + elfgen.sleb(0x1000)
    results = []
    for blob in (single, grouped):
        overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, blob)], lambda a: None,
                                                lambda a: None, image, 0)
        covered = sorted(a for region in image.regions for a in range(region.start, region.end, 8)
                         if overlay.covers(a))
        results.append((covered, summary.sources[0].skipped))
    assert results[0] == results[1] and results[0][0]


@pytest.mark.parametrize("ptrsize", [8, 4])
def test_empty_relr_bitmap_words_are_polled_for_cancellation(ptrsize):
    """A RELR table of one address and then bitmap words with no bit set yields nothing for a long time; the words
    themselves are counted for cancellation."""
    lib = elfgen.make_library(packing="aps2-rela", is64=ptrsize == 8, machine=183 if ptrsize == 8 else 40)
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    words = [0x1000] + [1] * (4 * relocs.CANCEL_STEP)
    blob = b"".join(word.to_bytes(ptrsize, "little") for word in words)
    with pytest.raises(AnalysisCancelled):
        relocs.build_overlay(info, [elf.PackedBlob("RELR", 0, blob, ptrsize)], lambda a: None, lambda a: None,
                             image, 0, should_cancel=lambda: True)
    polls = []
    relocs.build_overlay(info, [elf.PackedBlob("RELR", 0, blob, ptrsize)], lambda a: None, lambda a: None, image, 0,
                         should_cancel=lambda: polls.append(1) and False)
    assert len(polls) >= len(words) // relocs.CANCEL_STEP
    polls.clear()
    assert list(relocs.decode_relr(blob, ptrsize, should_cancel=lambda: polls.append(1) and False)) == [0x1000]
    assert len(polls) >= len(words) // relocs.CANCEL_STEP
    with pytest.raises(AnalysisCancelled):
        relocs.decode_relr(blob, ptrsize, should_cancel=lambda: True)


def test_bad_data_after_the_first_relocations_keeps_the_decoded_prefix():
    """A corrupt tail loses only the relocations after it, not the whole source (a cut-short APS2 blob)."""
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    items = [(lib.table + 8 * i, 1027, 0, 0x100 + i) for i in range(6)]
    whole = elfgen.encode_aps2(items, True, True, [(3, 8), (3, 8)])
    assert len(list(relocs.decode_aps2(whole, True, True))) == 6
    cut = whole[:-1]  # the last addend of the second group is missing
    with pytest.raises(ParseError):
        list(relocs.decode_aps2(cut, True, True))
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, cut)], lambda a: None,
                                            lambda a: None, image, 0)
    (source,) = summary.sources
    assert source.count >= 3 and source.overlaid == source.count
    assert "overlay used" in source.note and f"decoding stopped after {source.count} relocations" in source.note
    assert any(note.startswith("APS2 RELA: ") and note.endswith(f"only the first {source.count} relocations were "
                                                                 "decoded") for note in summary.notes)
    patched = image.with_overlay(overlay)
    assert [patched.ptr(lib.table + 8 * i) for i in range(3)] == [0x100, 0x101, 0x102]


def test_the_decoded_prefix_is_still_checked_against_the_view():
    """A prefix the view already holds is not overlaid (the sampling decides, as for a whole source)."""
    lib = elfgen.make_library(packing="aps2-rela")
    info = elf.parse_elf(lib.read, len(lib.data))
    image = elf.map_image(info, lib.read)
    items = [(lib.table + 8 * i, 1027, 0, 0x100 + i) for i in range(6)]
    cut = elfgen.encode_aps2(items, True, True, [(3, 8), (3, 8)])[:-1]
    overlay, summary = relocs.build_overlay(info, [elf.PackedBlob("APS2 RELA", 0, cut)],
                                            lambda a: 0x100 + (a - lib.table) // 8, lambda a: None, image, 0)
    (source,) = summary.sources
    assert len(overlay) == 0 and source.applied_by_view and "decoding stopped after" in source.note
