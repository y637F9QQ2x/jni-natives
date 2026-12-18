"""Seeded fuzzing of every core parser (at least 2000 mutated inputs reach each one).

Mutations: 1 to 8 bit flips, truncation at a random length, appended junk,
inflated length fields (far above their cap, at the cap and one below it:
APS2 counts and group sizes, ``e_phnum``, ``DT_*SZ``, ``p_filesz``), deep
``[`` chains, and data that points at the same long strings again and
again.  A parser may raise only :class:`ParseError` (or its subclass
:class:`LimitError`); the scanner and the map builder raise nothing.

Every case draws its input from its own seed (``SEED * 100003 + case``), so
a failure replays from the case number, and a slow case is timed twice on
the same input.  The CPU-time bounds (:func:`time.process_time`) are
opt-in: ``JNI_NATIVES_PERF=1`` enforces a tight 50 ms per case and the
module budget.  By default every case still runs with all its functional
assertions, but no elapsed time is asserted.
"""

from __future__ import annotations

import os
import random
import struct
import time

import pytest

import elfgen
from elfgen import CODE, table_image
from jni_natives.core import bind, elf, jni, relocs, scan
from jni_natives.core.errors import ParseError
from jni_natives.core.memory import MemoryImage, Region
from jni_natives.core.model import (CallerArgs, ConcreteCall, ConstArg, ExportName, FindClassArg, LoadArg, ParamArg,
                                    RegisterCall, RegistrationRecord, UnknownArg)

SEED = 20261216
CASES = 2000
#: CPU-time algorithmic-regression guards (time.process_time), not benchmarks: load from other processes
#: does not count against them.  The module bound counts CPU time from this module's import, so it also covers
#: collection and the test files that run before it; about 17 s of it are used under coverage on a fast machine.
#: Every elapsed-time assertion below is opt-in (``JNI_NATIVES_PERF=1``); by default the work and every
#: functional assertion still run, only the clock comparison is skipped (slow shared CI runners).
PERF = bool(os.environ.get("JNI_NATIVES_PERF"))
CASE_SECONDS = 0.05  # compared only with JNI_NATIVES_PERF set
MODULE_SECONDS = 60.0
#: Small limit the expanding decoder is fuzzed with (the stretch parser runs with the real one).
EXPAND_LIMIT = 1 << 12
_STARTED = time.process_time()


def _rng(base: int, case: int) -> random.Random:
    """The generator of one case: a case replays from its number alone."""
    return random.Random((SEED + base) * 100003 + case)


def _flip(data: bytes, rng: random.Random) -> bytes:
    if not data:
        return data
    out = bytearray(data)
    for _ in range(rng.randint(1, 8)):
        index = rng.randrange(len(out))
        out[index] ^= 1 << rng.randrange(8)
    return bytes(out)


def _mutate(data: bytes, rng: random.Random, inflate=()) -> bytes:
    choice = rng.randrange(6 if inflate else 4)
    if choice == 0:
        return _flip(data, rng)
    if choice == 1:
        return data[:rng.randrange(len(data) + 1)]
    if choice == 2:
        return data + bytes(rng.randrange(256) for _ in range(rng.randint(1, 64)))
    if choice == 3:
        return _flip(data[:rng.randrange(len(data) + 1)], rng)
    return rng.choice(inflate)(data, rng)


def _timed(function, *args):
    """Run ``function``; return what it raised (or None).  With ``JNI_NATIVES_PERF`` set, fail when it uses more
    than ``CASE_SECONDS`` of CPU time twice in a row on this input."""
    elapsed = []
    outcome = None
    for _attempt in range(2):
        start = time.process_time()
        try:
            function(*args)
            outcome = None
        except ParseError as exc:
            outcome = exc
        elapsed.append(time.process_time() - start)
        if not PERF or elapsed[-1] < CASE_SECONDS:
            return outcome
    raise AssertionError(f"{function.__name__} took {min(elapsed):.3f} s of CPU time")


def _near_cap(cap: int, rng: random.Random) -> int:
    """A value just under, at or just over ``cap``, or far above it."""
    return rng.choice([cap - 1, cap, cap + 1, cap * 2, 2 ** 31, 2 ** 62])


# --------------------------------------------------------------------------- ELF headers and blobs


def _elf_seeds():
    return [elfgen.make_library(packing=p, is64=is64, big_endian=big, machine=m, abs_symbol=abs_symbol).data
            for p, is64, big, m, abs_symbol in (("aps2-rela", True, False, 183, True), ("aps2-rel", False, False, 40, False),
                                                ("relr", True, True, 62, True), ("android-relr", False, True, 3, False),
                                                ("rela", True, False, 243, True), ("rel", False, False, 40, True))]


def _inflate_phnum(data, rng):
    at = 0x38 if data[4] == 2 else 0x2C
    value = rng.choice([elf.MAX_PHNUM - 1, elf.MAX_PHNUM, elf.MAX_PHNUM + 1, 0xFFFF])
    return data[:at] + struct.pack("<H" if data[5] == 1 else ">H", value) + data[at + 2:]


def _inflate_filesz(data, rng):
    is64, order = data[4] == 2, "<" if data[5] == 1 else ">"
    phoff = 64 if is64 else 52
    index = rng.randrange(4)
    at = phoff + index * (56 if is64 else 32) + (32 if is64 else 16)
    top = (1 << 62) if is64 else 0xFFFFFFF0
    value = struct.pack(order + ("Q" if is64 else "I"), rng.choice([top, len(data), len(data) + 1, 16 * 65537]))
    return data[:at] + value + data[at + len(value):]


def _inflate_dynsz(data, rng):
    is64, order = data[4] == 2, "<" if data[5] == 1 else ">"
    word = "Q" if is64 else "I"
    out = bytearray(data)
    for tag in (elfgen.DT_ANDROID_RELASZ, elfgen.DT_ANDROID_RELSZ, elfgen.DT_RELRSZ, elfgen.DT_ANDROID_RELRSZ,
                elfgen.DT_RELASZ, elfgen.DT_RELSZ):
        needle = struct.pack(order + word, tag)
        at = bytes(out).find(needle, 0x2000)
        if at >= 0:
            size = struct.calcsize(word)
            value = rng.choice([elf.MAX_BLOB - 1, elf.MAX_BLOB, elf.MAX_BLOB + 1, (1 << 40) if is64 else 0xFFFFFF00])
            out[at + size:at + 2 * size] = struct.pack(order + word, value)
    return bytes(out)


def _inflate_aps2_in_place(data, rng):
    """Replace an APS2 blob by one zero-byte group of a count at (or just under) the limit."""
    at = data.find(b"APS2")
    if at < 0:
        return data
    count = rng.choice([relocs.DEFAULT_LIMIT - 1, relocs.DEFAULT_LIMIT, relocs.DEFAULT_LIMIT + 1])
    start = rng.choice([0, 0x8000 + 0x2000, 0x7000000000, -0x40])
    blob = b"APS2" + elfgen.sleb(count) + elfgen.sleb(start) + elfgen.sleb(count) + elfgen.sleb(15) + \
        elfgen.sleb(rng.choice([0, 4, 8, -8])) + elfgen.sleb(rng.choice([1027, 23, 8, 257 | 1 << 32])) + \
        elfgen.sleb(rng.randrange(-0x100, 0x10000))
    return data[:at] + blob + data[at + len(blob):]


ELF_STAGES = ("parse_elf", "packed_blobs", "dynsym_value", "map_image", "overlay_for_elf", "find_tables")


def _elf_case(data: bytes, delta: int, indexes, stages) -> None:
    read = lambda offset, size: data[offset:offset + size]  # noqa: E731
    stages["parse_elf"] += 1
    info = elf.parse_elf(read, len(data))
    stages["packed_blobs"] += 1
    elf.packed_blobs(info, read)
    stages["dynsym_value"] += 1
    nchain = elf.dynsym_count(info, read)
    for index in indexes:
        elf.dynsym_value(info, read, index)
        elf.dynsym_value(info, read, index, nchain)
    stages["map_image"] += 1
    image = elf.map_image(info, read, delta)
    stages["overlay_for_elf"] += 1
    overlay, _summary = relocs.overlay_for_elf(info, read, image, delta, plain=bool(indexes[0] & 1))
    stages["overlays"] += bool(overlay)
    stages["find_tables"] += 1
    scan.find_tables(image.with_overlay(overlay), None)


def test_fuzz_elf_headers_relocations_and_scan():
    seeds = _elf_seeds()
    inflations = (_inflate_phnum, _inflate_filesz, _inflate_dynsz, _inflate_aps2_in_place)
    counts = dict.fromkeys(ELF_STAGES + ("overlays",), 0)
    case = 0
    while min(counts[s] for s in ELF_STAGES) < CASES and case < 8 * CASES:
        rng = _rng(0, case)
        data = _mutate(rng.choice(seeds), rng, inflations)
        delta = rng.choice([0, 0x1000, -0x1000, 0x7F000000])
        indexes = [rng.choice([0, 1, 2, 3, rng.randrange(1 << 16), rng.randrange(1 << 40)]) for _ in range(4)]
        stages = dict.fromkeys(counts, 0)
        _timed(_elf_case, data, delta, indexes, stages)
        for name in counts:
            counts[name] += min(1, stages[name])
        case += 1
    assert min(counts[s] for s in ELF_STAGES) >= CASES, counts
    assert counts["overlays"] >= CASES // 4, counts  # the overlay is exercised, not only its early exits


# --------------------------------------------------------------------------- APS2 and RELR


def _aps2_seeds():
    seeds = []
    for flags in range(16):
        rela = bool(flags & 8) or flags & 4 == 0
        items = [(0x1000 + 8 * i, 1027, 0, 0x40 if flags & 4 else 0x40 + i) for i in range(1, 6)]
        if flags & 12 == 4:
            continue
        seeds.append((elfgen.encode_aps2(items, rela, True, [(5, flags)], initial=0x1000), rela))
    return seeds


def _inflate_aps2(data, rng):
    value = rng.choice([2 ** 31, 2 ** 62, relocs.DEFAULT_LIMIT, EXPAND_LIMIT])
    if rng.random() < 0.5:
        return b"APS2" + elfgen.sleb(value) + data[5:]
    return data[:6] + elfgen.sleb(value) + data[7:]


def _inflate_aps2_at_the_cap(data, rng):
    """One zero-byte group (every field grouped) of a count at or just under a limit."""
    count = rng.choice([relocs.DEFAULT_LIMIT - 1, relocs.DEFAULT_LIMIT, EXPAND_LIMIT - 1, EXPAND_LIMIT])
    return b"APS2" + elfgen.sleb(count) + elfgen.sleb(rng.randrange(1 << 20)) + elfgen.sleb(count) + \
        elfgen.sleb(15) + elfgen.sleb(rng.choice([0, 8, -8])) + elfgen.sleb(1027) + elfgen.sleb(rng.randrange(99))


def _aps2_case(data: bytes, rela: bool, is64: bool) -> None:
    for _stretch in relocs._aps2_stretches(data, rela, is64, relocs.DEFAULT_LIMIT):
        pass
    for _reloc in relocs.decode_aps2(data, rela, is64, limit=EXPAND_LIMIT):
        pass


def test_fuzz_aps2():
    seeds = _aps2_seeds() + [(bytes.fromhex("415053320900010ba8890283088e06080b08830821d58201b1fd7eb27fa98301aafd7e6"
                                            "fef8201"), True)]
    for case in range(CASES):
        rng = _rng(1, case)
        blob, rela = rng.choice(seeds)
        data = _mutate(blob, rng, (_inflate_aps2, _inflate_aps2_at_the_cap))
        _timed(_aps2_case, data, rela if rng.random() < 0.9 else not rela, rng.random() < 0.7)


def _relr_case(data: bytes, ptrsize: int, big: bool) -> None:
    relocs.decode_relr(data, ptrsize, big)
    relocs.decode_relr(data, ptrsize, big, limit=50)


def test_fuzz_relr():
    rng = random.Random(SEED + 2)
    seeds = [(elfgen.encode_relr(sorted({0x4000 + p * rng.randrange(0, 300) for _ in range(40)}), p, big), p, big)
             for p in (4, 8) for big in (False, True)]
    seeds.append(((0x1000).to_bytes(8, "little") + ((1 << 63) | 1).to_bytes(8, "little") * 512, 8, False))
    for case in range(CASES):
        rng = _rng(2, case)
        blob, ptrsize, big = rng.choice(seeds)
        _timed(_relr_case, _mutate(blob, rng), ptrsize, big)


def _plain_case(data: bytes, rela: bool, is64: bool) -> None:
    list(relocs.decode_rel_table(data, rela, is64))


def test_fuzz_plain_relocation_tables():
    seed = b"".join(elfgen._plain((0x1000 + 8 * i, 1027, i % 3, i), True, True, "<") for i in range(8))
    for case in range(CASES):
        rng = _rng(3, case)
        data = _mutate(seed, rng)
        _timed(_plain_case, data, rng.random() < 0.5, rng.random() < 0.5)


# --------------------------------------------------------------------------- JNI text


DESCRIPTORS = ["(II)I", "(Ljava/lang/String;)Ljava/lang/String;", "(JD)J", "([[Ljava/lang/Object;[B)V",
               "!(ZBCSIJFD)V", "()La/b/C;"]


def test_fuzz_method_descriptors():
    alphabet = "()[;LV/IJDZBCSF!$x."
    for case in range(CASES):
        rng = _rng(4, case)
        kind = rng.randrange(4)
        if kind == 0:
            text = _mutate(rng.choice(DESCRIPTORS).encode(), rng).decode("latin-1")
        elif kind == 1:
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(40)))
        elif kind == 2:
            text = "(" + "[" * rng.choice([254, 255, 256, 5000, 100000]) + "I)V"
        else:
            text = "(" + rng.choice("IJLD") * rng.randrange(200, 300) + ")V"
        _timed(jni.parse_method_descriptor, text)


def test_fuzz_modified_utf8():
    seeds = [b"abc", b"a\xc0\x80b", "é€".encode(), b"\xed\xa0\xbd\xed\xb8\x80", b"com/example/Native"]
    for case in range(CASES):
        rng = _rng(5, case)
        if rng.random() < 0.5:
            data = _mutate(rng.choice(seeds), rng)
        else:
            data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 64)))
        _timed(jni.decode_mutf8, data)


def test_fuzz_export_names():
    seeds = ["Java_com_example_jni_Native_add", "Java_a_b_1c_x_1y__Ljava_lang_String_2", "Java_p_C__0d83d_0de00__",
             "_Java_a_B_m@8", "Java_p__000dcn_000ef_na_000efve___3I", "Java_a_B_m__Lcom__1x_Y_2",
             "_Java_com_example_Foo_bar"]
    alphabet = "Java_0123abcdef_ZL@"
    for case in range(CASES):
        rng = _rng(6, case)
        if rng.random() < 0.6:
            text = _mutate(rng.choice(seeds).encode(), rng).decode("latin-1")
        else:
            text = "Java_" + "".join(rng.choice(alphabet) for _ in range(rng.randrange(60)))
        start = time.process_time()
        result = jni.decode_export(text, 0, rng.random() < 0.3, rng.random() < 0.3)
        if PERF:
            assert time.process_time() - start < 1.0  # CPU-time algorithmic-regression guard, not a benchmark
        if result is not None:
            assert jni.is_method_name(result.method)
        jni.wrapper_role(text)


# --------------------------------------------------------------------------- scanning


def _scan_case(image: MemoryImage) -> None:
    cache = scan.ScanCache(image)
    result = scan.find_tables(image, None, cache=cache)
    for table in result.tables:
        scan.parse_table_at(image, table.address, len(table.entries), cache=cache)
    for addr in range(image.start, min(image.end, image.start + 0x80), image.ptrsize):
        scan.read_entry(image, addr)
        scan.read_entry(image, addr, lenient=True)
    try:
        scan.parse_table_at(image, image.start + 0x2000, None, lenient=True)
    except ParseError:
        pass
    notes = []
    # every entry may start a table (as the map command searches), and at most one record per target is kept
    starts = [e.address for t in result.tables for e in t.entries] or [image.end - 3 * image.ptrsize]
    records = scan.find_registration_records(image, None, starts, cache=cache, notes=notes, max_bytes=1 << 20)
    assert len(records) <= len(set(starts)) and len({r.table for r in records}) == len(records)


def _reuse_seed(ptrsize: int, rng: random.Random) -> MemoryImage:
    """Data that points at the same long strings again and again: a name that is also a late-failing descriptor,
    a long valid signature, and a class name that fails on its last character (before a table pointer)."""
    fmt = "<" + ("Q" if ptrsize == 8 else "I")
    late = b"(" + b"I" * 253 + b"Q"
    signature = b"(" + b"Ljava/lang/String;" * 60 + b")V"
    bad_class = b"a" * 4094 + b";"
    strings = 0x8000
    long_name = strings
    sig_at = long_name + 1001
    class_at = sig_at + len(signature) + 1
    blob = b"m" * 1000 + b"\0" + signature + b"\0" + bad_class + b"\0"
    slots = []
    for _ in range(512):
        pick = rng.randrange(4)
        if pick == 0:
            slots += [CODE, CODE, CODE]
        elif pick == 1:
            slots += [long_name, sig_at, CODE + 4 * rng.randrange(64)]
        elif pick == 2:
            slots += [class_at, 0x100000]
        else:
            slots += [long_name, CODE]
    data = b"".join(struct.pack(fmt, value) for value in slots)
    regions = [Region(CODE, late + b"\0" + b"\0" * 0x100, "code", True, False, True),
               Region(strings, blob, "strings"), Region(0x100000, data, "data", True, True)]
    return MemoryImage(regions, ptrsize=ptrsize)


def test_fuzz_scanner():
    rows = [("add", "(II)I", 0x10), ("echo", "(Ljava/lang/String;)Ljava/lang/String;", 0x21), ("mix", "(JD)J", 0x30)]
    seeds = [table_image(rows, ptrsize=p, big_endian=big, thumb=p == 4, extra_strings=["com/x/Y"])[0]
             for p in (4, 8) for big in (False, True)]
    seeds += [_reuse_seed(p, random.Random(SEED + p)) for p in (4, 8)]
    for case in range(CASES):
        rng = _rng(7, case)
        image = rng.choice(seeds)
        regions = []
        for region in image.regions:
            data = region.data if rng.random() < 0.5 else _mutate(region.data, rng)
            regions.append(Region(region.start, data, region.name, region.readable, region.writable,
                                  region.executable))
        mutated = MemoryImage(regions, ptrsize=image.ptrsize, big_endian=image.big_endian, thumb=image.thumb)
        assert _timed(_scan_case, mutated) is None


# --------------------------------------------------------------------------- the map builder


def _random_arg(rng: random.Random, addresses):
    kind = rng.randrange(6)
    if kind == 0:
        return ConstArg(rng.choice(addresses + [rng.randrange(1 << 64), -5, 0]))
    if kind == 1:
        return LoadArg(rng.choice(addresses + [rng.randrange(1 << 32)]))
    if kind == 2:
        return ParamArg(rng.randrange(-2, 6))
    if kind == 3:
        inner = _random_arg(rng, addresses) if rng.random() < 0.7 else ConstArg(rng.choice(addresses))
        for _ in range(rng.choice([1, 1, 2, 70])):
            inner = FindClassArg(inner)
        return inner
    if kind == 4:
        return UnknownArg("x" * rng.randrange(5))
    return "junk"


def _spellings(rng: random.Random, count: int):
    """One class and method spelled many ways (the ``_0xxxx`` escape), at a few addresses."""
    out = []
    for index in range(count):
        symbol = "Java_com_x_" + "".join(rng.choice(["Y", "_00059"]) for _ in range(1)) + f"_add{index % 3}"
        out.append(ExportName(symbol, CODE + 0x100 + 4 * rng.randrange(8), "com/x/Y", rng.choice(["add", "echo"]),
                              rng.choice([None, "II", "Ljava/lang/String;"])))
    return out


def _map_inputs(image, tables, rng: random.Random):
    """Every argument of one map-builder case, drawn before the case is timed (a retry replays it)."""
    addresses = [t.address for t in tables] + [e.address for t in tables for e in t.entries]
    addresses += [e.name_ptr for t in tables for e in t.entries] + [CODE, image.start]
    calls = [RegisterCall(rng.randrange(1 << 16), rng.randrange(4), "via", _random_arg(rng, addresses),
                          _random_arg(rng, addresses), _random_arg(rng, addresses), rng.random() < 0.5)
             for _ in range(rng.randrange(6))]
    callers = {f: [CallerArgs(rng.randrange(1 << 16), rng.randrange(4),
                              tuple(_random_arg(rng, addresses) for _ in range(rng.randrange(5))))
                   for _ in range(rng.randrange(4))] for f in range(4)}
    extra = [ConcreteCall(1, 2, jni.ENV_REGISTER_VIA if rng.random() < 0.5 else "v", _random_arg(rng, addresses),
                          _random_arg(rng, addresses), _random_arg(rng, addresses), rng.random() < 0.5)]
    exports = [ExportName("Java_x", rng.choice(addresses + [CODE + 0x10]), rng.choice(["com/x/Y", "a"]),
                          rng.choice(["add", "echo", "z"]), rng.choice([None, "I", "Q", "II", "[[I"]))
               for _ in range(rng.randrange(4))]
    if rng.random() < 0.2:
        exports += _spellings(rng, rng.choice([50, 300]))
    records = [RegistrationRecord(0, rng.choice(["com/x/Y", "b"]), rng.choice(addresses)) for _ in range(2)]
    return (calls, callers, extra, exports, records, rng.random() < 0.5, rng.choice(["jlong", "int64_t"]))


def _map_case(image, tables, inputs) -> None:
    calls, callers, extra, exports, records, stdcall, jlong = inputs
    concrete, _notes = bind.instantiate(calls, callers)
    nmap = bind.build_map(image, tables, list(concrete) + extra, (), exports, records, image.ptrsize, stdcall,
                          jlong, lambda a: a % 3 == 0)
    for method in nmap.methods:
        if method.prototype is not None:
            method.prototype.render("f", "jint")


def test_fuzz_map_builder_with_random_arguments():
    rows = [("add", "(II)I", 0x10), ("add", "(J)V", 0x10), ("echo", "(Ljava/lang/String;)Ljava/lang/String;", 0x20)]
    image, _table, _where = table_image(rows, extra_strings=["com/x/Y"])
    tables = scan.find_tables(image, None).tables
    many = [("add", f"({'I' * (i % 40)})V", 0x10 + 4 * (i % 50)) for i in range(600)]
    big_image, big_table, _where = table_image(many, extra_strings=["com/x/Y"])
    big_tables = scan.find_tables(big_image, None).tables
    for case in range(CASES):
        rng = _rng(8, case)
        if rng.random() < 0.05:
            chosen, chosen_tables = big_image, big_tables
        else:
            chosen, chosen_tables = image, (tables if rng.random() < 0.8 else ())
        inputs = _map_inputs(chosen, chosen_tables, rng)
        assert _timed(_map_case, chosen, chosen_tables, inputs) is None


def test_the_module_stays_well_within_its_time_budget():
    elapsed = time.process_time() - _STARTED
    assert elapsed >= 0
    if PERF:
        assert elapsed < MODULE_SECONDS  # CPU-time algorithmic-regression guard


@pytest.mark.parametrize("seed", range(3))
def test_inflated_counts_fail_fast(seed):
    rng = random.Random(SEED + 100 + seed)
    blob = b"APS2" + elfgen.sleb(rng.choice([2 ** 31, 2 ** 62])) + elfgen.sleb(0)
    start = time.process_time()
    with pytest.raises(ParseError):
        list(relocs.decode_aps2(blob, True, True))
    if PERF:
        assert time.process_time() - start < CASE_SECONDS  # CPU-time algorithmic-regression guard


def test_cases_replay_from_their_number():
    first = _rng(0, 1234)
    second = _rng(0, 1234)
    assert [first.random() for _ in range(5)] == [second.random() for _ in range(5)]
