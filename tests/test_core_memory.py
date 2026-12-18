from __future__ import annotations

import struct

import pytest

from jni_natives.core.errors import LimitError, ParseError
from jni_natives.core.memory import WINDOW_OVERLAP, MemoryImage, Region, RelocOverlay


def _image(*regions, ptrsize=8, big=False, overlay=None, thumb=False):
    return MemoryImage(regions, ptrsize=ptrsize, big_endian=big, overlay=overlay, thumb=thumb)


def test_unsupported_pointer_size():
    with pytest.raises(ParseError):
        MemoryImage([], ptrsize=2)
    with pytest.raises(ValueError):
        RelocOverlay(ptrsize=3)


def test_overlapping_regions_are_cut_or_dropped():
    image = _image(Region(0x1000, b"A" * 0x100), Region(0x1080, b"B" * 0x100), Region(0x1010, b"C" * 0x10),
                   Region(-0x10, b"D" * 4), Region(0x5000, b""))
    assert [(r.start, r.end) for r in image.regions] == [(0x1000, 0x1100), (0x1100, 0x1180)]
    assert image.read(0x1100, 2) == b"BB" and len(image.dropped) == 3
    assert image.start == 0x1000 and image.end == 0x1180
    empty = _image()
    assert empty.start == 0 and empty.end == 0 and empty.region_at(0) is None


def test_reads_are_bounds_checked():
    image = _image(Region(0x100, bytes(range(16))))
    assert image.read(0x104, 4) == bytes([4, 5, 6, 7])
    assert image.is_mapped(0x100, 16) and not image.is_mapped(0x100, 17) and not image.is_mapped(0x10f, -1)
    for addr, size in ((0xF0, 1), (0x10C, 8), (0x100, -1)):
        with pytest.raises(ParseError):
            image.read(addr, size)
    with pytest.raises(ParseError):
        image.read("0x100", 1)  # type: ignore[arg-type]
    assert image.region_at("x") is None  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        image.ptrs(0x100, -1)


def test_pointers_in_both_byte_orders_and_sizes():
    data = struct.pack("<QQ", 0x1122334455667788, 2)
    assert _image(Region(0, data)).ptr(0) == 0x1122334455667788
    assert _image(Region(0, data), big=True).ptr(8) == 2 << 56
    assert _image(Region(0, data), ptrsize=4).ptrs(0, 2) == (0x55667788, 0x11223344)


def test_executable_checks_and_thumb_bit():
    image = _image(Region(0x1000, b"\0" * 0x100, executable=True), Region(0x2000, b"\0" * 0x10), ptrsize=4,
                   thumb=True)
    assert image.is_executable(0x1000) and not image.is_executable(0x2000) and not image.is_executable(0x500)
    assert not image.is_executable(None)  # type: ignore[arg-type]
    assert image.code_address(0x1010) == (0x1010, False)
    assert image.code_address(0x1011) == (0x1010, True)
    assert image.code_address(0x2001) is None and image.code_address(0x2000) is None
    plain = _image(Region(0x1000, b"\0" * 0x100, executable=True))
    # outside ARM, bit 0 is part of the address: x86 functions may start anywhere
    assert plain.code_address(0x1011) == (0x1011, False) and plain.code_address(0x1201) is None
    assert image.byte_at(0x1000) == 0 and image.byte_at(0x500) is None and image.slot_count == (0x100 + 0x10) // 4


def test_cstring_limits():
    image = _image(Region(0, b"hello\0world"))
    assert image.cstring(0) == b"hello" and image.cstring(5) == b""
    with pytest.raises(ParseError, match="unterminated"):
        image.cstring(6)
    with pytest.raises(LimitError):
        _image(Region(0, b"x" * 100 + b"\0")).cstring(0, 10)
    with pytest.raises(ParseError):
        image.cstring(0x100)
    assert image.cstring(0, 5) == b"hello"


def test_overlay_explicit_and_implicit_values():
    data = struct.pack("<4Q", 0x10, 0x20, 0x30, 0x40)
    overlay = RelocOverlay([(0x1000, 0xAAAA), (0x1008, -1)], [0x1010, 0x1000], delta=0x100, ptrsize=8)
    image = _image(Region(0x1000, data), overlay=overlay)
    assert len(overlay) == 3 and overlay and overlay.covers(0x1010) and not overlay.covers(0x1018)
    assert image.ptr(0x1000) == 0xAAAA  # explicit wins over implicit
    assert image.ptr(0x1008) == (1 << 64) - 1
    assert image.ptr(0x1010) == 0x130
    assert image.ptr(0x1018) == 0x40 and image.raw_ptr(0x1000) == 0x10
    assert image.ptrs(0x1000, 4) == (0xAAAA, (1 << 64) - 1, 0x130, 0x40)
    plain = image.with_overlay(None)
    assert plain.ptr(0x1000) == 0x10 and plain.regions is image.regions and image.ptr(0x1000) == 0xAAAA
    assert not RelocOverlay() and _image(Region(0, data), overlay=RelocOverlay()).overlay is None


def test_overlay_masks_to_the_pointer_size_and_ignores_misaligned_slots():
    overlay = RelocOverlay([(0x2, 0x1_0000_0005)], [0x4, -8, 1 << 70], delta=-0x10, ptrsize=4)
    assert overlay.lookup(0x2, 0) == 5 and overlay.lookup(0x4, 0x8) == 0xFFFFFFF8
    values = [1, 2, 3]
    overlay.patch(0, values, 4)
    assert values == [1, 0xFFFFFFF2, 3]  # 0x2 is not a slot start of this window


def test_ranges_in_merges_and_filters():
    image = _image(Region(0x1000, b"\0" * 0x100, executable=True), Region(0x2000, b"\0" * 0x100),
                   Region(0x3000, b"\0" * 0x100, readable=False))
    spans = image.ranges_in([(0x1080, 0x2080), (0x2040, 0x20C0), (0x3000, 0x3100), (5, 4), ("a", 3)])
    assert [(r.start, lo, hi) for r, lo, hi in spans] == [(0x1000, 0x1080, 0x1100), (0x2000, 0x2000, 0x20C0)]
    assert [r.start for r, _lo, _hi in image.ranges_in(None, executable=False)] == [0x2000]
    assert [r.start for r, _lo, _hi in image.ranges_in(None, executable=True)] == [0x1000]


def test_windows_overlap_so_an_entry_across_a_boundary_is_whole():
    count = 20
    data = b"".join(struct.pack("<Q", i) for i in range(count))
    image = _image(Region(0x1000, data))
    windows = list(image.windows(0x1000, 0x1000 + 8 * count, slots=8))
    assert [addr for addr, _values in windows] == [0x1000, 0x1030, 0x1060]
    assert all(len(values) <= 8 for _a, values in windows)
    # every three-slot run starting at slot i lies whole in some window that considers starts < len - 2
    seen = set()
    for addr, values in windows:
        for index in range(len(values) - 2):
            seen.add((addr - 0x1000) // 8 + index)
    assert seen == set(range(count - 2))
    assert WINDOW_OVERLAP == 2
    with pytest.raises(ValueError):
        list(image.windows(0x1000, 0x1100, slots=2))


def test_windows_align_and_apply_the_overlay():
    data = bytes(4) + struct.pack("<3I", 1, 2, 3)
    overlay = RelocOverlay([(0x108, 99)], [0x10C], delta=0x10, ptrsize=4)
    image = _image(Region(0x100, data), ptrsize=4, overlay=overlay)
    assert list(image.windows(0x101, 0x110)) == [(0x104, (1, 99, 0x13))]
    assert list(image.windows(0x200, 0x300)) == []
    assert list(image.windows(0x101, 0x103)) == []


def test_overlay_from_arrays_sorts_and_keeps_the_last_value_of_a_slot():
    from array import array

    overlay = RelocOverlay.from_arrays(array("Q", [0x30, 0x10, 0x30, 0x20]), array("Q", [1, 2, 3, 4]),
                                       array("Q", [0x40, 0x10, 0x40, 0x08]), delta=0x100, ptrsize=8)
    assert [overlay.lookup(a, 0) for a in (0x10, 0x20, 0x30)] == [2, 4, 3]
    assert overlay.lookup(0x40, 1) == 0x101 and overlay.lookup(0x08, 1) == 0x101 and len(overlay) == 5
    ordered = RelocOverlay.from_arrays(array("Q", [0x10, 0x18]), array("Q", [(1 << 40) | 7, 9]), ptrsize=4)
    assert ordered.lookup(0x10, 0) == 7 and ordered.lookup(0x18, 0) == 9 and len(ordered) == 2
    assert len(RelocOverlay.from_arrays(array("Q"), array("Q"))) == 0
    with pytest.raises(ValueError):
        RelocOverlay.from_arrays(array("Q", [1]), array("Q"))
    with pytest.raises(ValueError):
        RelocOverlay.from_arrays(array("Q"), array("Q"), ptrsize=2)


# --------------------------------------------------------------------------- large overlays: chunked sorts, polling


def _shuffled_overlay_inputs(count: int, seed: int, spread: int):
    import random

    rng = random.Random(seed)
    addrs = [8 * rng.randrange(spread) for _ in range(count)]  # many repeated addresses, in no order
    values = [rng.randrange(1 << 64) for _ in range(count)]
    implicit = [8 * rng.randrange(spread + spread // 2) for _ in range(count // 2)]
    return addrs, values, implicit


def _check_overlay(overlay, addrs, values, implicit, delta, mask):
    expected = {}
    for addr, value in zip(addrs, values):
        expected[addr] = value & mask  # of repeated addresses the last value wins
    only_implicit = set(implicit) - set(expected)
    assert len(overlay) == len(expected) + len(only_implicit)
    assert all(overlay.lookup(addr, 0) == value for addr, value in expected.items())
    assert all(overlay.lookup(addr, 1) == (1 + delta) & mask for addr in only_implicit)
    assert list(overlay._exp_addr) == sorted(expected) and list(overlay._imp_addr) == sorted(only_implicit)


@pytest.mark.parametrize("ptrsize", [8, 4])
def test_a_shuffled_overlay_is_sorted_in_bounded_chunks_and_polls(monkeypatch, ptrsize):
    from array import array

    from jni_natives.core import memory
    from jni_natives.core.errors import AnalysisCancelled

    monkeypatch.setattr(memory, "SORT_CHUNK", 97)
    sizes = []

    def counting(items, **kwargs):
        out = sorted(items, **kwargs)
        sizes.append(len(out))
        return out

    monkeypatch.setattr(memory, "sorted", counting, raising=False)
    addrs, values, implicit = _shuffled_overlay_inputs(5000, ptrsize, 1500)
    polls = []
    overlay = RelocOverlay.from_arrays(array("Q", addrs), array("Q", values), array("Q", implicit), delta=0x40,
                                       ptrsize=ptrsize, should_cancel=lambda: polls.append(1) and False)
    _check_overlay(overlay, addrs, values, implicit, 0x40, (1 << (8 * ptrsize)) - 1)
    assert sizes and max(sizes) <= 97 and len(sizes) >= (5000 + 2500) // 97  # no sort over the whole overlay
    assert len(polls) >= len(sizes) + 5000 // memory.CANCEL_STEP
    with pytest.raises(AnalysisCancelled):
        RelocOverlay.from_arrays(array("Q", addrs), array("Q", values), array("Q", implicit), ptrsize=ptrsize,
                                 should_cancel=lambda: True)
    calls = []
    with pytest.raises(AnalysisCancelled):  # the merge is polled too, not only the chunk sorts
        RelocOverlay.from_arrays(array("Q", addrs), array("Q", values), ptrsize=ptrsize,
                                 should_cancel=lambda: calls.append(1) or len(calls) > len(addrs) // 97 + 2)


def test_an_overlay_larger_than_one_sort_chunk_keeps_the_last_value():
    from array import array

    from jni_natives.core import memory

    addrs, values, implicit = _shuffled_overlay_inputs(memory.SORT_CHUNK + 4096, 11, memory.SORT_CHUNK // 2)
    polls = []
    overlay = RelocOverlay.from_arrays(array("Q", addrs), array("Q", values), array("Q", implicit), delta=-8,
                                       should_cancel=lambda: polls.append(1) and False)
    _check_overlay(overlay, addrs, values, implicit, -8, (1 << 64) - 1)
    assert len(polls) >= len(addrs) // memory.CANCEL_STEP
