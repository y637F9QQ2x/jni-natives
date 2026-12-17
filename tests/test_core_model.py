from __future__ import annotations

import dataclasses

import pytest

from jni_natives.core.model import (ConstArg, FindClassArg, LoadArg, MethodDescriptor, MethodEntry, MethodTable,
                                    NativeMap, NativeMethod, ParamArg, Prototype, Region, RelocSource, RelocSummary,
                                    UnknownArg, arg_text, has_param)


def _entry(address, name="add", function=0x1000, thumb=False):
    return MethodEntry(address, name, "(II)I", MethodDescriptor(("I", "I"), "I"), function, thumb, 0x10, 0x20)


def test_results_are_frozen():
    desc = MethodDescriptor(("I",), "V")
    with pytest.raises(dataclasses.FrozenInstanceError):
        desc.ret = "I"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ConstArg(1).value = 2  # type: ignore[misc]


def test_region_geometry():
    region = Region(0x1000, b"\0" * 16, "data", True, True, False)
    assert region.end == 0x1010 and 0x1000 in region and 0x1010 not in region and "x" not in region


def test_descriptor_text_and_args():
    desc = MethodDescriptor(("I", "Ljava/lang/String;"), "V", fast=True)
    assert desc.args == "ILjava/lang/String;" and desc.text == "!(ILjava/lang/String;)V"
    assert MethodDescriptor((), "J").text == "()J"


def test_entry_function_pointer_keeps_the_thumb_bit():
    assert _entry(0, function=0x2000, thumb=True).fn_ptr == 0x2001
    assert _entry(0, function=0x2000).fn_ptr == 0x2000


def test_table_stride_and_end():
    table = MethodTable(0x100, (_entry(0x100), _entry(0x118)))
    assert table.stride == 0x18 and table.end == 0x130 and table.origin == "scan"
    single = MethodTable(0x200, (_entry(0x200),))
    assert single.stride == 0 and single.end == 0x201
    assert MethodTable(0x300, ()).end == 0x300


def test_prototype_render():
    proto = Prototype("jint", (("JNIEnv*", "env"), ("jobject", "obj"), ("jint", "arg1")))
    assert proto.render("f") == "jint f(JNIEnv* env, jobject obj, jint arg1)"
    stdcall = Prototype("void", (("JNIEnv*", "env"),), stdcall=True)
    assert stdcall.render("g") == "void __stdcall g(JNIEnv* env)"
    keep = Prototype("", (("JNIEnv*", "env"),))
    assert keep.render("h", "int32_t") == "int32_t h(JNIEnv* env)"
    with pytest.raises(ValueError):
        keep.render("h")


def test_reloc_summary_counts_the_overlaid_slots():
    summary = RelocSummary((RelocSource("RELR", 4, False, 4, 0), RelocSource("APS2 RELA", 3, True, 0, 1)), 0x1000)
    assert summary.overlaid == 4 and summary.delta == 0x1000 and RelocSummary().overlaid == 0


def test_has_param_looks_through_find_class():
    assert has_param(ParamArg(1))
    assert has_param(FindClassArg(FindClassArg(ParamArg(0))))
    assert not has_param(FindClassArg(ConstArg(4)))
    assert not has_param(UnknownArg("x")) and not has_param(LoadArg(8))


def test_arg_text():
    assert arg_text(ConstArg(0x10)) == "0x10"
    assert arg_text(LoadArg(0x20)) == "[0x20]"
    assert arg_text(ParamArg(2)) == "arg2"
    assert arg_text(UnknownArg("why")) == "unknown (why)"
    assert arg_text(FindClassArg(ConstArg(1))) == "FindClass(0x1)"
    assert arg_text("junk") == "?"  # type: ignore[arg-type]
    deep = ConstArg(1)
    for _ in range(40):
        deep = FindClassArg(deep)
    assert arg_text(deep).count("FindClass(") == 16


def test_native_map_functions():
    method = NativeMethod("a/B", "m", "()V", 0x40, False, "call", 0x10, 0x20, "Java_a_B_m", None)
    other = NativeMethod(None, "n", "()V", 0x30, False, "scan", 0x28, None, None, None)
    nmap = NativeMap((method, other, method))
    assert nmap.functions == (0x30, 0x40)
    assert NativeMap().notes == ()
