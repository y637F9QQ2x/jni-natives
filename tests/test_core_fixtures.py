"""End to end over the seven libraries clang and ld.lld built from ``tests/data/src/jni_table.c``.

Each library holds one ``JNINativeMethod`` table with three entries; the
tables differ only in how their pointers are relocated.  The expected table
addresses and function addresses in ``tests/data/fixtures.json`` are the
relocation targets llvm-readelf 21 lists for these files.
"""

from __future__ import annotations

import gzip
import json
import os

import pytest

from jni_natives.core import bind, elf, relocs, scan
from jni_natives.core.memory import MemoryImage, Region
from jni_natives.core.model import ConcreteCall, ConstArg, FindClassArg

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
with open(os.path.join(DATA, "fixtures.json"), encoding="utf-8") as _handle:
    RECORDS = json.load(_handle)
PROTOTYPES = ["jint Java_com_example_jni_Native_add(JNIEnv* env, jobject obj, jint arg1, jint arg2)",
              "jstring Java_com_example_jni_Native_echo(JNIEnv* env, jobject obj, jstring arg1)",
              "jlong Java_com_example_jni_Native_mix(JNIEnv* env, jobject obj, jlong arg1, jdouble arg2)"]


def _load(name):
    with open(os.path.join(DATA, name + ".gz"), "rb") as handle:
        raw = gzip.decompress(handle.read())
    read = lambda offset, size: raw[offset:offset + size]  # noqa: E731
    return raw, read, elf.parse_elf(read, len(raw))


def _scan(name, delta=0, overlay=True):
    raw, read, info = _load(name)
    image = elf.map_image(info, read, delta)
    summary = None
    if overlay:
        reloc_overlay, summary = relocs.overlay_for_elf(info, read, image, delta, plain=True)
        image = image.with_overlay(reloc_overlay)
    return image, scan.find_tables(image, None), summary, info


@pytest.mark.parametrize("name", sorted(RECORDS))
@pytest.mark.parametrize("delta", [0, 0x7F000000])
def test_every_fixture_yields_the_three_entries(name, delta):
    record = RECORDS[name]
    image, result, summary, info = _scan(name, delta)
    assert info.machine_name == record["machine"]
    (table,) = result.tables
    assert table.address == record["table"] + delta
    assert [[e.name, e.signature] for e in table.entries] == record["entries"]
    assert [e.function for e in table.entries] == [f + delta for f in record["functions"]]
    assert [e.thumb for e in table.entries] == [record["thumb"]] * 3
    assert [s.kind for s in summary.sources] == [record["relocations"]]
    assert image.cstring(table.entries[0].name_ptr) == b"add"


@pytest.mark.parametrize("name", ["a64_aps2.so", "x64_aps2.so", "a64_plainrela.so"])
def test_explicit_addend_tables_are_found_only_through_the_overlay(name):
    _image, result, _summary, _info = _scan(name, overlay=False)
    assert result.tables == ()


@pytest.mark.parametrize("name", ["arm_aps2.so", "arm_thumb_aps2.so", "a64_androidrelr.so", "a64_gnurelr.so"])
def test_implicit_addend_tables_need_the_overlay_only_when_rebased(name):
    assert len(_scan(name, 0, overlay=False)[1].tables) == 1
    assert _scan(name, 0x10000, overlay=False)[1].tables == ()
    image, result, summary, _info = _scan(name, 0x10000)
    assert len(result.tables) == 1 and summary.sources[0].overlaid == 9


@pytest.mark.parametrize("name", ["a64_aps2.so", "x64_aps2.so", "a64_androidrelr.so"])
def test_a_view_that_already_holds_the_relocated_values(name):
    raw, read, info = _load(name)
    delta = 0x40000
    image = elf.map_image(info, read, delta)
    overlay, _summary = relocs.overlay_for_elf(info, read, image, delta)
    applied = image.with_overlay(overlay)
    regions = []
    for region in image.regions:
        data = bytearray(region.data)
        for addr in range(region.start, region.end - 7, 8):
            data[addr - region.start:addr - region.start + 8] = applied.ptr(addr).to_bytes(8, "little")
        regions.append(Region(region.start, bytes(data), "", True, region.writable, region.executable))
    relocated = MemoryImage(regions, ptrsize=8)
    second, summary = relocs.overlay_for_elf(info, read, relocated, delta)
    assert len(second) == 0 and summary.sources[0].applied_by_view
    assert len(scan.find_tables(relocated, None).tables) == 1


@pytest.mark.parametrize("name", sorted(RECORDS))
def test_prototypes_and_names_with_the_registered_class(name):
    image, result, _summary, _info = _scan(name)
    record = RECORDS[name]
    raw = _load(name)[0]
    class_at = raw.index(record["class"].encode())  # the read-only segment is mapped at its file offset
    assert image.cstring(class_at) == record["class"].encode()
    call = ConcreteCall(0x10, 0x10, "RegisterNatives (JNIEnv slot 215)", FindClassArg(ConstArg(class_at)),
                        ConstArg(record["table"]), ConstArg(3))
    nmap = bind.build_map(image, result.tables, [call], ptrsize=image.ptrsize)
    assert [m.prototype.render(m.jni_name) for m in nmap.methods] == PROTOTYPES
    assert {m.class_name for m in nmap.methods} == {record["class"]}
