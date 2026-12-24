from __future__ import annotations

import gzip
import os

import binaryninja as bn
import pytest

import elfgen
import jniviews
from jni_natives import bn_adapter as adapter
from jni_natives.core.bind import build_map, instantiate
from jni_natives.core.errors import AnalysisCancelled
from jni_natives.core.model import ConstArg, FindClassArg, LoadArg, ParamArg, UnknownArg
from jni_natives.core.scan import find_tables

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLASS = "com/example/jni/Native"


def fixture(name):
    with open(os.path.join(DATA, name + ".gz"), "rb") as handle:
        return gzip.decompress(handle.read())


def a64_view(**kwargs):
    raw = fixture("a64_aps2.so")
    view = jniviews.view_from_elf(raw, **kwargs)
    return view, raw


# --------------------------------------------------------------------------- view inputs


def test_image_from_view_reads_file_backed_segments_only():
    view = bn.BinaryView(b"\x11" * 0x300, start=0x1000, segments=[
        bn.Segment(0x1000, 0x100, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable),
        bn.Segment(0x1100, 0x200, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable, 0x80),
        bn.Segment(0x1300, 0x10, 0)])
    image = adapter.image_from_view(view)
    assert [(r.start, r.end, r.executable, r.writable) for r in image.regions] == [
        (0x1000, 0x1100, True, False), (0x1100, 0x1180, False, True)]
    capped = adapter.image_from_view(view, max_bytes=0x120)
    assert [r.start for r in capped.regions] == [0x1000]
    assert any("larger than" in text for _l, text, _g in bn.LOG)


def test_image_from_a_view_without_segments_and_arm_thumb():
    view = bn.BinaryView(b"\0" * 64, start=0x400, segments=[])
    image = adapter.image_from_view(view)
    assert [(r.start, r.end) for r in image.regions] == [(0x400, 0x440)] and not image.thumb
    arm = jniviews.view_from_elf(fixture("arm_aps2.so"))
    assert adapter.image_from_view(arm).thumb and adapter.view_arch(arm) == (4, False)


def test_view_arch_falls_back_to_eight_bytes():
    view = bn.BinaryView(b"", arch=bn.Architecture("weird", 2))
    assert adapter.view_arch(view) == (8, False)
    big = bn.BinaryView(b"", arch=bn.Architecture("ppc", 4, bn.Endianness.BigEndian))
    assert adapter.view_arch(big) == (4, True)


def test_scan_ranges_skip_code_and_fall_back_to_data_segments():
    view, _raw = a64_view()
    ranges = adapter.scan_ranges(view)
    starts = {start for start, _end in ranges}
    assert 0x84A8 in starts and 0x43F4 not in starts and 0x2C0 not in starts  # .data.rel.ro, not .text/.rela.dyn
    bare, _raw = a64_view(sections=False)
    assert adapter.scan_ranges(bare) == [(0x0, 0x3F4), (0x84A8, 0x84A8 + 0xB58)]
    code_only = bn.BinaryView(b"\0" * 16, segments=[bn.Segment(0, 16)])
    assert adapter.scan_ranges(code_only) is None
    extern = bn.BinaryView(b"\0" * 16, sections=[bn.Section("extern", 0, 8, bn.SectionSemantics.ExternalSectionSemantics),
                                                 bn.Section(".got", 8, 8)])
    assert adapter.scan_ranges(extern) == []


def test_raw_reader_and_rebase_delta():
    view, raw = a64_view(delta=0x10000)
    read, size = adapter.raw_reader(view)
    assert size == len(raw) and read(0, 4) == b"\x7fELF" and adapter.rebase_delta(view) == 0x10000
    orphan = bn.BinaryView(b"\0" * 8)
    assert adapter.raw_reader(orphan) is None
    orphan.views["Raw"] = bn.BinaryView(raw, view_type="Raw")
    assert adapter.raw_reader(orphan)[1] == len(raw)
    empty = bn.BinaryView(b"", parent_view=bn.BinaryView(b"", view_type="Raw"))
    assert adapter.raw_reader(empty) is None

    class Broken:
        def get_view_of_type(self, name):
            raise RuntimeError("no")

    assert adapter.raw_reader(Broken()) is None

    class Odd:
        image_base = "x"

    assert adapter.rebase_delta(Odd()) == 0


def test_relocation_overlay():
    view, _raw = a64_view()
    image, summary = adapter.relocation_overlay(view, adapter.image_from_view(view))
    assert summary.sources[0].kind == "APS2 RELA" and summary.sources[0].overlaid == 9
    assert image.ptr(0x84A8 + 16) == 0x4484
    pe = bn.BinaryView(b"\0" * 16, view_type="PE")
    assert adapter.relocation_overlay(pe, adapter.image_from_view(pe))[1] is None
    lonely, _raw = a64_view(raw=False)
    _image, summary = adapter.relocation_overlay(lonely, adapter.image_from_view(lonely))
    assert "raw file is not available" in summary.notes[0]
    junk = bn.BinaryView(b"\0" * 64, parent_view=bn.BinaryView(b"\0" * 64, view_type="Raw"))
    _image, summary = adapter.relocation_overlay(junk, adapter.image_from_view(junk))
    assert "could not be read" in summary.notes[0]


def test_view_format_and_windows_x86():
    view = bn.BinaryView(b"", view_type="Raw", parent_view=None)
    assert adapter.view_format(view) == "Raw"
    child = bn.BinaryView(b"", view_type="Mapped", parent_view=view)
    assert adapter.view_format(child) == "Mapped"
    pe = bn.BinaryView(b"", view_type="PE", arch=bn.Architecture("x86", 4))
    assert adapter.is_pe_x86(pe)
    win = bn.BinaryView(b"", view_type="Mapped", arch=bn.Architecture("x86", 4),
                        platform=bn.Platform("windows-x86"))
    assert adapter.is_pe_x86(win) and not adapter.is_pe_x86(bn.BinaryView(b"", view_type="PE"))


# --------------------------------------------------------------------------- symbols


def test_view_symbols():
    view = bn.BinaryView(b"\0" * 0x400, arch=bn.Architecture("aarch64", 8))
    jniviews.define_symbols(view, [
        (bn.SymbolType.FunctionSymbol, 0x100, "Java_com_example_Native_add"),
        (bn.SymbolType.FunctionSymbol, 0x110, "Java_com_example_Native_sub__JJ"),
        (bn.SymbolType.FunctionSymbol, 0x120, "JNI_OnLoad"),
        (bn.SymbolType.FunctionSymbol, 0x130, "not_jni"),
        (bn.SymbolType.ImportedFunctionSymbol, 0x200, "jniRegisterNativeMethods"),
        (bn.SymbolType.FunctionSymbol, 0x210, "_JNIEnv::RegisterNatives"),
        (bn.SymbolType.ImportAddressSymbol, 0x300, "memcpy"),
    ])
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x140, "Java_com_example_Native_mine"))
    symbols = adapter.view_symbols(view, named_by_plugin=[0x110])
    assert [(e.address, e.method, e.arg_descriptor) for e in symbols.exports] == [(0x100, "add", None)]
    assert symbols.onload == [0x120]
    assert {a: s.label for a, s in symbols.wrappers.items()} == {0x200: "jniRegisterNativeMethods",
                                                                 0x210: "_JNIEnv::RegisterNatives"}


def test_pe_x86_exports_and_failing_symbol_queries():
    view = bn.BinaryView(b"\0" * 0x100, view_type="PE", arch=bn.Architecture("x86", 4))
    jniviews.define_symbols(view, [(bn.SymbolType.FunctionSymbol, 0x10, "_Java_a_B_c@8"),
                                   (bn.SymbolType.FunctionSymbol, 0x20, "_JNI_OnLoad@8")])
    symbols = adapter.view_symbols(view)
    assert [(e.class_name, e.method) for e in symbols.exports] == [("a/B", "c")] and symbols.onload == [0x20]

    class Failing(bn.BinaryView):
        def get_symbols_of_type(self, sym_type, start=None, length=None, namespace=None):
            raise RuntimeError("no symbols")

    assert adapter.view_symbols(Failing(b"")).exports == []
    assert adapter._symbols_of_type(object(), bn.SymbolType.FunctionSymbol) == []


def test_is_external():
    view = bn.BinaryView(b"\0" * 0x100, segments=[bn.Segment(0, 0x80), bn.Segment(0x80, 0x80,
                                                                              bn.SegmentFlag.SegmentReadable)])
    jniviews.define_symbols(view, [(bn.SymbolType.ImportedFunctionSymbol, 0x10, "puts")])
    view.add_fake_function(0x20).thunk = True
    view.add_fake_function(0x30)
    check = adapter.is_external(view)
    assert check(0x10) and check(0x20) and not check(0x30) and check(0x90) and check(0x10)


# --------------------------------------------------------------------------- candidates and IL


def _registered_view(form="struct", global_ref=False, ptrsize=8):
    view, raw = a64_view()
    class_at = raw.index(CLASS.encode())
    il, site = jniviews.onload_registration(view, 0x4400, class_at, 0x84A8, 3, ptrsize=ptrsize, form=form,
                                            global_ref=global_ref)
    jniviews.define_symbols(view, [(bn.SymbolType.FunctionSymbol, 0x4400, "JNI_OnLoad")])
    return view, il, site, class_at


def _calls(view, tables=()):
    symbols = adapter.view_symbols(view)
    return adapter.registration_calls(view, tables, symbols)


@pytest.mark.parametrize("form", ["struct", "add", "register"])
def test_register_natives_through_the_env_table(form):
    view, il, site, class_at = _registered_view(form)
    calls, callers, unresolved = _calls(view)
    (call,) = calls
    assert (call.site, call.function, call.clazz, call.methods, call.count) == (
        site, 0x4400, FindClassArg(ConstArg(class_at)), ConstArg(0x84A8), ConstArg(3))
    assert call.via_kind == "RegisterNatives (JNIEnv slot 215)" and callers == {} and unresolved == []


def test_find_class_through_new_global_ref():
    view, il, site, class_at = _registered_view(global_ref=True)
    (call,), _callers, _u = _calls(view)
    assert call.clazz == FindClassArg(ConstArg(class_at))


def test_32_bit_slots():
    view = bn.BinaryView(b"\0" * 0x100, arch=bn.Architecture("armv7", 4))
    il = jniviews.IL(view, 0x10, ("env",))
    target = il.env_fn("env", 215, 4, "add")
    il.call(target, [il.use("env", 0), il.const_ptr(0x80), il.const_ptr(0x40), il.const(2)])
    jniviews.define_symbols(view, [(bn.SymbolType.FunctionSymbol, 0x10, "JNI_OnLoad")])
    (call,), _c, _u = _calls(view)
    assert call.methods == ConstArg(0x40) and call.count == ConstArg(2)
    wrong = bn.BinaryView(b"\0" * 0x100, arch=bn.Architecture("aarch64", 8))
    il = jniviews.IL(wrong, 0x10, ("env",))
    il.call(il.env_fn("env", 215, 4, "add"), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])
    jniviews.define_symbols(wrong, [(bn.SymbolType.FunctionSymbol, 0x10, "JNI_OnLoad")])
    assert _calls(wrong)[0] == []  # 0x35c is not the 64-bit slot


def test_a_slot_offset_on_something_that_is_not_a_table_is_ignored():
    view = bn.BinaryView(b"\0" * 0x100)
    il = jniviews.IL(view, 0x10, ("obj",))
    il.call(il.load_struct(il.use("obj", 0), 0x6B8), [il.use("obj", 0), il.const(1), il.const(2), il.const(3)])
    il.call(il.load(il.add(il.use("obj", 0), il.const(0x6B8))), [il.const(1), il.const(1), il.const(2), il.const(3)])
    il.call(il.load(il.use("obj", 0)), [il.const(1)])
    jniviews.define_symbols(view, [(bn.SymbolType.FunctionSymbol, 0x10, "JNI_OnLoad")])
    assert _calls(view)[0] == []


def test_wrappers_and_class_strings():
    view = bn.BinaryView(b"\0" * 0x1000)
    jniviews.define_symbols(view, [(bn.SymbolType.ImportedFunctionSymbol, 0x800, "jniRegisterNativeMethods"),
                                   (bn.SymbolType.FunctionSymbol, 0x900,
                                    "_ZN7_JNIEnv15RegisterNativesEP7_jclassPK15JNINativeMethodi"),
                                   (bn.SymbolType.FunctionSymbol, 0x940, "_ZN7_JNIEnv9FindClassEPKc"),
                                   (bn.SymbolType.ImportAddressSymbol, 0xA00, "jniRegisterNativeMethods")])
    il = jniviews.IL(view, 0x100, ("env",))
    first = il.call(il.const_ptr(0x800), [il.use("env", 0), il.const_ptr(0x500), il.const_ptr(0x600), il.const(4)])
    il.call(il.const_ptr(0x940), [il.use("env", 0), il.const_ptr(0x520)], output="cls")
    second = il.call(il.const_ptr(0x900), [il.use("env", 0), il.use("cls"), il.const_ptr(0x700), il.const(1)])
    third = il.call(il.load(il.const_ptr(0xA00)), [il.use("env", 0), il.extern(0x540, 4), il.imported(0x610),
                                                   il.zx(il.const(2))])
    view.add_code_ref(first, 0x800, 0x100)
    calls, _callers, _u = _calls(view)
    assert [(c.site, c.via_kind, c.clazz, c.methods, c.count, c.class_is_string) for c in calls] == [
        (first, "jniRegisterNativeMethods", ConstArg(0x500), ConstArg(0x600), ConstArg(4), True),
        (second, "_JNIEnv::RegisterNatives", FindClassArg(ConstArg(0x520)), ConstArg(0x700), ConstArg(1), False),
        (third, "jniRegisterNativeMethods", ConstArg(0x544), ConstArg(0x610), ConstArg(2), True)]


def test_a_wrapper_named_only_at_its_address():
    view = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(view, 0x100, ("env",))
    site = il.call(il.const_ptr(0x800), [il.use("env", 0), il.const_ptr(0x500), il.const_ptr(0x600), il.const(4)])
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x800, "AndroidRuntime::registerNativeMethods"))
    evaluator = adapter._Evaluator(view, {})
    (call,) = evaluator.registrations(view.get_function_at(0x100))
    assert call.site == site and call.class_is_string


def test_class_name_pointer_loaded_from_data_and_unknown_values():
    view = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(view, 0x100, ("env",))
    il.call(il.env_fn("env", 6), [il.use("env", 0), il.load(il.const_ptr(0x700))], output="cls")
    loop = il.phi("table")
    obj = il.set("objcls", il.const(0))
    il.call(il.env_fn("env", 31), [il.use("env", 0), il.use("objcls")], output="ocls")
    il.call(il.env_fn("env", 215), [il.use("env", 0), il.use("cls"), il.use(loop.var.name), il.use("count", 3)])
    il.call(il.env_fn("env", 215), [il.use("env", 0), il.use("ocls"), il.load_struct(il.const_ptr(0x800), 8),
                                    il.add(il.const(1), il.const(2))])
    il.call(il.env_fn("env", 215), [il.use("env", 0), il.use("env", 0), il.load(il.use("env", 0)),
                                    il.add(il.use("env", 0), il.const(1))])
    calls, _c, _u = _calls(_onload(view))
    assert obj.version == 1
    assert calls[0].clazz == FindClassArg(LoadArg(0x700))
    assert calls[0].methods == UnknownArg("a value that depends on the path taken")
    assert calls[0].count == UnknownArg("a value that is not constant (var)")
    assert calls[1].clazz == UnknownArg("a class from GetObjectClass") and calls[1].methods == LoadArg(0x808)
    assert calls[1].count == ConstArg(3)
    assert calls[2].clazz == ParamArg(0) and calls[2].methods == UnknownArg(
        "a load from an address that is not constant") and calls[2].count == UnknownArg("a sum that is not constant")


def _onload(view, address=0x100):
    jniviews.define_symbols(view, [(bn.SymbolType.FunctionSymbol, address, "JNI_OnLoad")])
    return view


def test_the_function_table_may_come_through_a_phi():
    view = bn.BinaryView(b"\x00" * 0x1000)
    il = jniviews.IL(view, 0x100, ("env",))
    first = il.set("fns", il.load(il.use("env", 0)))
    second = il.set("fns", il.load(il.use("env", 0)))
    merged = il.next_ssa("fns")
    il.ssa_function.definitions[merged] = bn.MediumLevelILInstruction(bn.MediumLevelILOperation.MLIL_VAR_PHI, 0,
                                                                      dest=merged, src=[first, second, first])
    il.call(il.load_struct(il.use("fns"), 0x6B8), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])
    mixed = il.next_ssa("fns")
    il.ssa_function.definitions[mixed] = bn.MediumLevelILInstruction(bn.MediumLevelILOperation.MLIL_VAR_PHI, 0,
                                                                     dest=mixed, src=[first, il.ssa("env", 0)])
    il.call(il.load_struct(il.use("fns"), 0x6B8), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])
    empty = il.phi("fns")
    il.call(il.load_struct(il.use("fns"), 0x6B8), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])
    calls, _c, _u = _calls(_onload(view))
    assert len(calls) == 1 and empty.version == 5


def test_constant_values_from_the_dataflow():
    view = bn.BinaryView(b"\x00" * 0x1000)
    il = jniviews.IL(view, 0x100, ("env", "base"))
    total = il.add(il.use("base", 0), il.const(0x10))
    total._value = bn.RegisterValue(0x710, 0, bn.RegisterValueType.ConstantPointerValue)
    loaded = il.load(il.use("base", 0))
    loaded._value = bn.RegisterValue(4, 0, bn.RegisterValueType.ConstantValue)
    il.call(il.env_fn("env", 215), [il.use("env", 0), il.const(1), total, loaded])
    (call,), _c, _u = _calls(_onload(view))
    assert call.methods == ConstArg(0x710) and call.count == ConstArg(4)


def test_references_to_a_helper_are_capped(monkeypatch):
    view = bn.BinaryView(b"\x00" * 0x2000)
    helper = jniviews.IL(view, 0x100, ("env", "methods"))
    helper.call(helper.env_fn("env", 215), [helper.use("env", 0), helper.const(0), helper.use("methods", 0),
                                            helper.const(1)])
    for index in range(5):
        caller = jniviews.IL(view, 0x400 + 0x100 * index, ("env",))
        site = caller.call(caller.const_ptr(0x100), [caller.use("env", 0), caller.const_ptr(0xA00 + index)])
        view.add_code_ref(site, 0x100, caller.func.start)
    monkeypatch.setattr(adapter, "MAX_REFS", 2)
    _calls_found, callers, _u = adapter.registration_calls(view, (), adapter.ViewSymbols(),
                                                           functions=[view.get_function_at(0x100)])
    assert len(callers[0x100]) == 2 and any("first 2 references" in t for _l, t, _g in bn.LOG)


def test_missing_parameters_come_from_get_parameter_at():
    view = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(view, 0x100, ("env",))
    site = il.call(il.env_fn("env", 215), [il.use("env", 0), il.const(1), il.const_ptr(0x600)])
    il.func.parameters[(site, 3)] = bn.RegisterValue(5, 0, bn.RegisterValueType.ConstantValue)
    (call,), _c, _u = _calls(_onload(view))
    assert call.count == ConstArg(5)
    other = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(other, 0x100, ("env",))
    site = il.call(il.env_fn("env", 215), [il.use("env", 0)])
    (call,), _c, _u = _calls(_onload(other))
    assert call.methods == UnknownArg(f"Binary Ninja found no argument 2 at {site:#x}")


def test_values_from_the_dataflow_and_long_chains():
    view = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(view, 0x100, ("env",))
    unknown = bn.MediumLevelILInstruction(bn.MediumLevelILOperation.MLIL_VAR_SSA, 0, src=il.ssa("mystery", 4))
    known = bn.MediumLevelILInstruction(bn.MediumLevelILOperation.MLIL_VAR_SSA, 0, src=il.ssa("other", 2))
    known._value = bn.RegisterValue(0x600, 0, bn.RegisterValueType.ConstantPointerValue)
    il.set("c", il.const(9))
    for _ in range(12):
        il.set("c", il.use("c"))
    assert il.versions["c"] == 13
    il.call(il.env_fn("env", 215), [il.use("env", 0), unknown, known, il.use("c")])
    (call,), _c, _u = _calls(_onload(view))
    assert call.clazz == UnknownArg("a value that is not constant (var)") and call.methods == ConstArg(0x600)
    assert call.count == UnknownArg("the value is computed in more than 8 steps")


def test_a_helper_resolved_through_its_callers():
    view = bn.BinaryView(b"\0" * 0x2000)
    helper = jniviews.IL(view, 0x100, ("env", "name", "methods", "count"))
    helper.call(helper.env_fn("env", 6), [helper.use("env", 0), helper.use("name", 0)], output="cls")
    helper.call(helper.env_fn("env", 215), [helper.use("env", 0), helper.use("cls"), helper.use("methods", 0),
                                            helper.use("count", 0)])
    sites = []
    for start, name, table, count in ((0x400, 0x900, 0xA00, 2), (0x500, 0x920, 0xB00, 5)):
        caller = jniviews.IL(view, start, ("env",))
        site = caller.call(caller.const_ptr(0x100), [caller.use("env", 0), caller.const_ptr(name),
                                                     caller.const_ptr(table), caller.const(count)])
        view.add_code_ref(site, 0x100, start)
        sites.append(site)
    view.add_code_ref(0x1F00, 0x100, None)  # a reference outside any function
    view.add_code_ref(sites[0], 0x100, 0x400)  # the same call seen twice
    calls, callers, _u = adapter.registration_calls(view, (), adapter.ViewSymbols(),
                                                    functions=[view.get_function_at(0x100)])
    assert [c.clazz for c in calls] == [FindClassArg(ParamArg(1))]
    assert [(c.site, c.args[1:]) for c in callers[0x100]] == [
        (sites[0], (ConstArg(0x900), ConstArg(0xA00), ConstArg(2))),
        (sites[1], (ConstArg(0x920), ConstArg(0xB00), ConstArg(5)))]
    concrete, _notes = instantiate(calls, callers)
    assert [(c.clazz, c.methods, c.count) for c in concrete] == [
        (FindClassArg(ConstArg(0x900)), ConstArg(0xA00), ConstArg(2)),
        (FindClassArg(ConstArg(0x920)), ConstArg(0xB00), ConstArg(5))]


def test_helpers_two_levels_up():
    view = bn.BinaryView(b"\0" * 0x2000)
    helper = jniviews.IL(view, 0x100, ("env", "methods"))
    helper.call(helper.env_fn("env", 215), [helper.use("env", 0), helper.const(0), helper.use("methods", 0),
                                            helper.const(1)])
    middle = jniviews.IL(view, 0x300, ("env", "methods"))
    site = middle.call(middle.const_ptr(0x100), [middle.use("env", 0), middle.use("methods", 0)])
    view.add_code_ref(site, 0x100, 0x300)
    top = jniviews.IL(view, 0x500, ("env",))
    top_site = top.call(top.const_ptr(0x300), [top.use("env", 0), top.const_ptr(0xC00)])
    view.add_code_ref(top_site, 0x300, 0x500)
    calls, callers, _u = adapter.registration_calls(view, (), adapter.ViewSymbols(),
                                                    functions=[view.get_function_at(0x100)])
    assert set(callers) == {0x100, 0x300}
    (concrete,), _notes = instantiate(calls, callers)
    assert concrete.methods == ConstArg(0xC00) and concrete.chain == (site, top_site)


def test_functions_without_il_and_broken_instructions_are_skipped(monkeypatch):
    view = bn.BinaryView(b"\0" * 0x1000)
    broken = view.add_fake_function(0x100)
    broken.mlil_error = RuntimeError("no IL")
    il = jniviews.IL(view, 0x200, ("env",))
    site = il.call(il.env_fn("env", 215), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])
    il.mlil._instructions[0].broken = True
    calls, _c, _u = adapter.registration_calls(view, (), adapter.ViewSymbols(),
                                               functions=[broken, view.get_function_at(0x200)])
    assert calls == [] and any("no IL" in text for _l, text, _g in bn.LOG)
    monkeypatch.setattr(adapter, "MAX_IL_INSTRUCTIONS", 0)
    other = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(other, 0x200, ("env",))
    il.call(il.env_fn("env", 215), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])
    assert adapter.registration_calls(other, (), adapter.ViewSymbols(),
                                      functions=[other.get_function_at(0x200)])[0] == []
    assert site


def test_registration_calls_poll_cancellation():
    view, il, site, class_at = _registered_view()
    symbols = adapter.view_symbols(view)
    with pytest.raises(AnalysisCancelled):
        adapter.registration_calls(view, (), symbols, cancelled=lambda: True)
    messages = []
    adapter.registration_calls(view, (), symbols, progress=messages.append)
    assert messages and messages[0].startswith("Reading registration calls")


def test_candidates_come_from_tables_onload_callees_and_wrappers():
    view, raw = a64_view()
    image, _summary = adapter.relocation_overlay(view, adapter.image_from_view(view))
    tables = find_tables(image, adapter.scan_ranges(view)).tables
    referencing = view.add_fake_function(0x4400)
    referencing.callees = [0x4420, 0x9999]
    view.add_fake_function(0x4420)
    view.add_code_ref(0x4404, 0x84A8 + 8, 0x4400)
    onload = view.add_fake_function(0x4440)
    chain = [view.add_fake_function(0x4460 + 0x10 * i) for i in range(6)]
    onload.callees = [chain[0].start]
    for first, second in zip(chain, chain[1:]):
        first.callees = [second.start]
    wrapper_caller = view.add_fake_function(0x4480 + 0x100)
    view.add_code_ref(0x4584, 0x4700, 0x4580)
    symbols = adapter.ViewSymbols([], [0x4440, 0x9999], {0x4700: None})
    found = {f.start for f in adapter.candidate_functions(view, tables, symbols)}
    assert {0x4400, 0x4420, 0x4440, 0x4580} <= found
    assert {c.start for c in chain[:3]} <= found and chain[4].start not in found
    assert wrapper_caller.start in found
    with pytest.raises(AnalysisCancelled):
        adapter.candidate_functions(view, tables, symbols, cancelled=lambda: True)


def test_callees_that_fail_are_logged():
    class Bad:
        start = 0x10

        @property
        def callee_addresses(self):
            raise RuntimeError("no calls")

    assert adapter._callees(bn.BinaryView(b""), Bad()) == []
    assert any("no callees" in text for _l, text, _g in bn.LOG)


# --------------------------------------------------------------------------- types


def test_jlong_width_check():
    view = bn.BinaryView(b"")
    assert adapter.jlong_type(view) == "jlong"
    view.define_user_type("jlong", bn.Type("typedef", 4, "jlong"))
    assert adapter.jlong_type(view) == "int64_t"
    view.define_user_type("jlong", bn.Type("typedef", 8, "jlong"))
    assert adapter.jlong_type(view) == "jlong"

    class Broken:
        def get_type_by_name(self, name):
            raise RuntimeError("no")

    assert adapter.jlong_type(Broken()) == "jlong"


def test_ensure_types_defines_only_missing_names():
    view = bn.BinaryView(b"")
    view.define_user_type("jint", bn.Type("typedef", 4, "jint", target="int"))
    view.define_user_type("jobject", bn.Type("pointer", 8, "jobject"))
    summary = adapter.ApplySummary()
    defined = adapter.ensure_types(view, summary)
    assert "jint" not in defined and "jobject" not in defined and "jclass" in defined and "JNIEnv" in defined
    assert view.get_type_by_name("jint").target == "int" and summary.types_defined == len(defined)
    assert "typedef jint jsize;" in view.parsed_sources[0] and "jobject;" not in view.parsed_sources[0].split(
        "typedef jobject jclass;")[0]
    assert adapter.ensure_types(view, summary) == []
    failing = bn.BinaryView(b"")
    failing.fail_parse = "jboolean"
    summary = adapter.ApplySummary()
    assert adapter.ensure_types(failing, summary) == [] and summary.errors == 1


def test_ensure_types_tolerates_unreadable_types_and_define_failures():
    class View(bn.BinaryView):
        def get_type_by_name(self, name):
            if name == "jint":
                raise RuntimeError("unreadable")
            return super().get_type_by_name(name)

        def define_user_type(self, name, type_obj):
            if str(name) == "jbyte":
                raise RuntimeError("refused")
            super().define_user_type(name, type_obj)

    view = View(b"")
    summary = adapter.ApplySummary()
    defined = adapter.ensure_types(view, summary)
    assert "jint" not in defined and "jbyte" not in defined and summary.errors == 1


# --------------------------------------------------------------------------- applying


def _mapped(view, raw, *, exports=(), stdcall=False, jlong="jlong"):
    image, _summary = adapter.relocation_overlay(view, adapter.image_from_view(view))
    tables = find_tables(image, adapter.scan_ranges(view)).tables
    symbols = adapter.view_symbols(view)
    calls, callers, unresolved = adapter.registration_calls(view, tables, symbols)
    concrete, _notes = instantiate(calls, callers)
    return build_map(image, tables, concrete, unresolved, list(exports) or symbols.exports, ptrsize=8,
                     stdcall=stdcall, jlong_type=jlong, is_external=adapter.is_external(view))


def test_apply_map_names_types_comments_tags_and_refs():
    view, il, site, class_at = _registered_view()
    for address in (0x4484, 0x4490):
        view.add_fake_function(address)
    nmap = _mapped(view, None)
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert view.undo_groups == 1 and summary.errors == 0
    assert summary.functions_created == 1 and summary.functions_named == 3 and summary.functions_typed == 3
    assert view.get_function_at(0x4498) is not None
    assert view.get_symbol_at(0x4484).name == "Java_com_example_jni_Native_add"
    assert view.get_function_at(0x4490).user_type.text.startswith("jstring (JNIEnv* env, jobject obj, jstring")
    var = view.get_data_var_at(0x84A8)
    assert var.type.text == "JNINativeMethod[0x3]" and summary.tables_typed == 1
    assert (0x84A8 + 16, 0x4484) in view.data_refs and len(view.data_refs) == 9
    assert view.comments[0x84A8] == "[jni-natives] com/example/jni/Native.add(II)I -> Java_com_example_jni_Native_add"
    assert view.get_function_at(0x4484).comments[0x4484].startswith("[jni-natives] native com/example/jni/Native.add")
    assert view.get_function_at(0x4400).comments[site].startswith("[jni-natives] RegisterNatives (JNIEnv slot 215)")
    assert [t.data for t in view.get_function_at(0x4484).tags] == ["com/example/jni/Native.add(II)I"]
    state = view.query_metadata(adapter.STATE_KEY)
    assert state["version"] == 2 and sorted(state["named"]) == ["0x4484", "0x4490", "0x4498"]
    assert state["named"]["0x4484"] == "Java_com_example_jni_Native_add" and list(state["tables"]) == ["0x84a8"]
    assert state["tables"]["0x84a8"] == "JNINativeMethod[0x3]"
    assert state["typed"]["0x4490"] == view.get_function_at(0x4490).user_type.text
    # a second run changes nothing visible and adds no duplicate tag
    before = (dict(view.comments), [list(f.tags) for f in view.functions])
    again = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert again.tags == 0 and again.functions_named == 0 and again.comments == 0 and again.functions_typed == 3
    assert (dict(view.comments), [list(f.tags) for f in view.functions]) == before


def test_user_names_and_types_are_kept_but_the_plugins_own_are_updated():
    view, il, site, class_at = _registered_view()
    user = view.add_fake_function(0x4484)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x4484, "my_add"))
    user.user_type, _name = view.parse_type_string("int32_t f(int32_t a)")
    auto = view.add_fake_function(0x4490)
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, 0x4490, "sub_4490"))
    ours = view.add_fake_function(0x4498)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x4498, "old_name"))
    ours.user_type, _name = view.parse_type_string("void f()")
    # an earlier run applied exactly this name and this prototype, and nobody changed them since
    view.store_metadata(adapter.STATE_KEY, {"version": 2, "named": {"0x4498": "old_name"},
                                            "typed": {"0x4498": ours.user_type.text}, "tables": {}})
    summary = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert view.get_symbol_at(0x4484).name == "my_add" and summary.names_kept == 1
    assert user.user_type.text == "int32_t (int32_t a)" and summary.types_kept == 1
    assert view.get_symbol_at(0x4490).name == "Java_com_example_jni_Native_echo"
    assert view.get_symbol_at(0x4498).name == "Java_com_example_jni_Native_mix"
    assert ours.user_type.text.startswith("jlong")
    assert auto.user_type is not None


def test_edits_made_after_a_run_are_kept_by_the_next_run():
    view, il, site, class_at = _registered_view()
    view.add_fake_function(0x4484)
    first = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert first.functions_named == 3 and view.get_symbol_at(0x4498).name == "Java_com_example_jni_Native_mix"
    # the user renames one function, fixes a prototype (a static native: jclass) and retypes the table
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x4484, "my_add"))
    mix = view.get_function_at(0x4498)
    mix.user_type, _name = view.parse_type_string("jlong f(JNIEnv* env, jclass clazz, jlong a, jdouble b)")
    view.define_user_data_var(0x84A8, bn.Type("primitive", 8, "uint64_t"))
    second = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert view.get_symbol_at(0x4484).name == "my_add" and second.names_kept == 1
    assert mix.user_type.text == "jlong (JNIEnv* env, jclass clazz, jlong a, jdouble b)" and second.types_kept == 1
    assert view.get_data_var_at(0x84A8).type.text == "uint64_t" and second.tables_kept == 1
    # what the user left alone is still the plugin's and is updated
    assert second.functions_typed == 2 and view.get_symbol_at(0x4490).name == "Java_com_example_jni_Native_echo"
    state = adapter.load_state(view)
    assert state["named"][0x4484] == "Java_com_example_jni_Native_add"  # the record of what was applied stays


def test_undo_then_run_again_and_an_old_state_version():
    view, il, site, class_at = _registered_view()
    adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    # an undo puts the analysis names back; the state still records the plugin's names, which no longer match
    for address in (0x4484, 0x4490, 0x4498):
        del view._user_symbols[address]
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, address, f"sub_{address:x}"))
        view.get_function_at(address).user_type = None
    again = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert again.functions_named == 3 and again.functions_typed == 3 and again.names_kept == 0
    # a version 1 state (addresses only) is not trusted: a name it lists is kept as the user's
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x4484, "renamed"))
    view.store_metadata(adapter.STATE_KEY, {"version": 1, "named": [0x4484], "typed": [], "tables": []})
    third = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert view.get_symbol_at(0x4484).name == "renamed" and third.names_kept == 1


def test_options_turn_each_change_off():
    view, il, site, class_at = _registered_view()
    options = adapter.ApplyOptions(name_functions=False, type_functions=False, type_tables=False,
                                   tag_functions=False)
    summary = adapter.apply_map(view, _mapped(view, None), options)
    assert summary.functions_named == summary.functions_typed == summary.tables_typed == summary.tags == 0
    assert summary.types_defined == 0 and view.get_tag_type(adapter.TAG_TYPE) is None
    assert summary.functions_created == 3 and summary.data_refs == 9 and summary.comments > 0


def test_tables_typed_by_the_user_are_kept():
    view, il, site, class_at = _registered_view()
    view.data_vars[0x84A8] = bn.DataVariable(0x84A8, bn.Type("primitive", 8, "uint64_t"), False)
    summary = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert summary.tables_kept == 1 and view.get_data_var_at(0x84A8).type.text == "uint64_t"
    view.data_vars[0x84A8] = bn.DataVariable(0x84A8, bn.Type("primitive", 8, "uint64_t"), True)
    summary = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert summary.tables_typed == 1


def test_thumb_functions_are_created_on_the_thumb_platform():
    lib = elfgen.make_library(is64=False, machine=40, packing="aps2-rel", thumb=True)
    view = jniviews.view_from_elf(lib.data)
    nmap = _mapped(view, None)
    assert all(m.thumb for m in nmap.methods)
    adapter.apply_map(view, nmap, adapter.ApplyOptions())
    func = view.get_function_at(lib.functions[0])
    assert func is not None and func.platform.name == "linux-thumb2"
    assert view.get_function_at(lib.functions[0] + 1) is None


def test_no_platform_means_no_new_functions():
    view, il, site, class_at = _registered_view()
    view._platform = None
    summary = adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert summary.functions_created == 0 and summary.functions_named == 0


def test_shared_and_external_functions():
    image_lib = elfgen.make_library(methods=(("a", "(I)V"), ("b", "(J)V")))
    view = jniviews.view_from_elf(image_lib.data)
    nmap = _mapped(view, None)
    first = nmap.methods[0]
    import dataclasses
    shared = dataclasses.replace(nmap, methods=tuple(dataclasses.replace(m, function=first.function, shared=True,
                                                                         class_name="x/Y", jni_name="Java_x_Y_" + m.method,
                                                                         prototype=None)
                                                     for m in nmap.methods))
    summary = adapter.apply_map(view, shared, adapter.ApplyOptions())
    assert summary.functions_named == 0 and summary.functions_typed == 0 and summary.tags == 1
    external = dataclasses.replace(nmap, methods=tuple(dataclasses.replace(m, external=True) for m in nmap.methods))
    summary = adapter.apply_map(bn.BinaryView(b""), dataclasses.replace(external, tables=()), adapter.ApplyOptions())
    assert summary.functions_created == 0 and summary.comments == 0


def test_exports_keep_their_return_type():
    view = bn.BinaryView(b"\0" * 0x100, platform=bn.Platform("linux-aarch64", bn.Architecture()))
    func = view.add_fake_function(0x10)
    func.auto_type, _name = view.parse_type_string("int32_t f(void* a, void* b, int32_t c)")
    other = view.add_fake_function(0x20)
    from jni_natives.core.model import ExportName

    exports = [ExportName("Java_a_B_c__I", 0x10, "a/B", "c", "I"), ExportName("Java_a_B_d__I", 0x20, "a/B", "d", "I")]
    nmap = build_map(adapter.image_from_view(view), (), exports=exports)
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert func.user_type.text == "int32_t (JNIEnv* env, jobject obj, jint arg1)" and summary.functions_typed == 1
    assert other.user_type is None and any("return type is unknown" in t for _l, t, _g in bn.LOG)
    assert summary.functions_named == 0
    func.user_type = None
    func.auto_type, _name = view.parse_type_string("int32_t f()")
    view.fail_parse = "int32_t jni_native"
    adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert any("could not be used" in t for _l, t, _g in bn.LOG)


def test_cancelling_reverts_everything():
    view, il, site, class_at = _registered_view()
    nmap = _mapped(view, None)
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 2

    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions(), cancelled=cancel)
    assert summary.cancelled and summary.reverted and view.reverted == 1
    assert view.comments == {} and view.data_vars == {} and view.get_function_at(0x4484) is None
    with pytest.raises(KeyError):
        view.query_metadata(adapter.STATE_KEY)


def test_begin_commit_undo_fallback():
    view, il, site, class_at = _registered_view()
    nmap = _mapped(view, None)

    class Plain:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "undoable_transaction":
                raise AttributeError(name)
            return getattr(self._inner, name)

    wrapped = Plain(view)
    summary = adapter.apply_map(wrapped, nmap, adapter.ApplyOptions())
    assert summary.functions_named == 3 and view.undo_groups == 1
    view2, _il, _site, _c = _registered_view()
    summary = adapter.apply_map(Plain(view2), _mapped(view2, None), adapter.ApplyOptions(),
                                cancelled=lambda: True)
    assert summary.cancelled and summary.reverted and view2.comments == {}

    class NoRevert(Plain):
        def __getattr__(self, name):
            if name in ("undoable_transaction", "revert_undo_actions"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    view3, _il, _site, _c = _registered_view()
    summary = adapter.apply_map(NoRevert(view3), _mapped(view3, None), adapter.ApplyOptions(),
                                cancelled=lambda: True)
    assert summary.cancelled and not summary.reverted


def test_errors_are_counted_and_logged_up_to_a_limit(monkeypatch):
    view, il, site, class_at = _registered_view()
    nmap = _mapped(view, None)

    def refuse(*args, **kwargs):
        raise RuntimeError("refused")

    monkeypatch.setattr(view, "add_user_data_ref", refuse)
    monkeypatch.setattr(view, "create_user_function", refuse)
    monkeypatch.setattr(adapter, "MAX_LOGGED_ERRORS", 2)
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert summary.errors == 4
    warnings = [t for level, t, _g in bn.LOG if level == "warn"]
    assert any("only the first 2" in t for t in warnings) and sum("could not apply" in t for t in warnings) == 2
    assert len(summary.rows()) == 12


def test_site_comment_failures_are_errors(monkeypatch):
    view, il, site, class_at = _registered_view()
    nmap = _mapped(view, None)
    func = view.get_function_at(0x4400)

    def refuse(addr, comment):
        raise RuntimeError("refused")

    monkeypatch.setattr(func, "set_comment_at", refuse)
    from jni_natives.core.model import Unresolved
    import dataclasses
    nmap = dataclasses.replace(nmap, unresolved=(Unresolved(site, 0x4400, "x"), Unresolved(1, 0x9999, "y")))
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert summary.errors == 2


def test_missing_jninativemethod_type_is_an_error():
    view, il, site, class_at = _registered_view()
    nmap = _mapped(view, None)
    view.fail_parse = "JNINativeMethod"
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions(type_functions=False))
    assert summary.errors >= 1 and summary.tables_typed == 0


def test_state_is_read_tolerantly():
    view = bn.BinaryView(b"")
    assert adapter.load_state(view) == {"named": {}, "typed": {}, "tables": {}}
    for value in ("junk", {"version": 2, "named": [1]}, {"version": True, "named": {"0x1": "a"}},
                  {"version": 1, "named": [1], "typed": [1]}, {"version": 3, "named": {"0x1": "a"}},
                  {"version": 2, "named": "x", "tables": None,
                   "typed": {"0x1": "a", "zz": "b", "0x2": 5, "0xq": "c", "0x3": "t", "-0x4": "d",
                             f"{1 << 64:#x}": "e"}}):
        view._metadata[adapter.STATE_KEY] = value
        state = adapter.load_state(view)
        assert state["named"] == {} and state["tables"] == {}
    assert adapter.load_state(view)["typed"] == {1: "a", 3: "t"}


def test_state_store_failures_are_logged(monkeypatch):
    view, il, site, class_at = _registered_view()

    def refuse(key, md, flags=None, isAuto=None):
        raise ValueError("no metadata")

    monkeypatch.setattr(view, "store_metadata", refuse)
    adapter.apply_map(view, _mapped(view, None), adapter.ApplyOptions())
    assert any("could not store" in t for _l, t, _g in bn.LOG)


def test_logging_and_messages():
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", adapter.LOGGER_NAME)
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True
    adapter.show_message("T", "x", error=True)
    adapter.show_message("T", "y", warning=True)
    adapter.show_message("T", "z")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    adapter.show_report(None, "T", "md", "txt")
    view = bn.BinaryView(b"")
    adapter.show_report(view, "T", "md", "txt")
    assert bn.REPORTS[-2][0] is None and bn.REPORTS[-1][0] is view


def test_ui_probe_failure_is_false(monkeypatch):
    def broken():
        raise RuntimeError("no UI")

    monkeypatch.setattr(bn, "core_ui_enabled", broken)
    assert adapter.ui_enabled() is False


def test_default_names():
    for name in ("sub_401000", "j_sub_10", "data_4010", "nullsub_1"):
        assert adapter.is_default_name(name)
    for name in ("main", "sub_main", "Java_a_B_c"):
        assert not adapter.is_default_name(name)


# ---------------------------------------------------------------------------
# Read counts, caps, cancellation and failing API calls


def test_candidates_look_at_each_function_and_callee_once(monkeypatch):
    view, raw = a64_view()
    image, _summary = adapter.relocation_overlay(view, adapter.image_from_view(view))
    tables = find_tables(image, adapter.scan_ranges(view)).tables
    caller = view.add_fake_function(0x4400)
    view.add_fake_function(0x4420)
    caller.callees = [0x4420] * 50_000 + [0x9999] * 1000
    for index in range(4096):
        view.add_code_ref(0x4404 + 4 * index, 0x84A8 + 8 * (index % 9), 0x4400)
    onload = view.add_fake_function(0x4440)
    onload.callees = [0x4440, 0x4420] * 1000  # calls itself and the same callee from many sites
    lookups = []
    real = view.get_function_at

    def counting(addr, plat=None):
        lookups.append(addr)
        return real(addr, plat)

    monkeypatch.setattr(view, "get_function_at", counting)
    found = adapter.candidate_functions(view, tables, adapter.ViewSymbols([], [0x4440], {}))
    assert {f.start for f in found} == {0x4400, 0x4420, 0x4440}
    assert len(lookups) < 20, len(lookups)


def test_the_image_read_from_a_view_is_capped_by_the_file_size():
    """Segments that map the same file bytes again and again cannot make the image larger than the file allows."""
    raw = bn.BinaryView(b"\x7fELF" + b"\0" * 0xFFC, view_type="Raw")
    segments = [bn.Segment(0x80000 * i, 0x80000, bn.SegmentFlag.SegmentReadable) for i in range(8)]
    view = bn.BinaryView(b"\x11" * 0x400000, segments=segments, parent_view=raw)
    image = adapter.image_from_view(view)
    assert sum(len(r.data) for r in image.regions) == 2 * 0x80000  # 4 x 4 KiB + 1 MiB allows two segments
    assert sum("is not read" in text for _l, text, _g in bn.LOG) == 6
    alone = bn.BinaryView(b"\x11" * 0x400000, segments=segments)  # no file: only the absolute limit applies
    assert sum(len(r.data) for r in adapter.image_from_view(alone).regions) == 0x400000


def test_a_rebase_that_the_image_bases_misstate_is_checked_against_the_file():
    raw = fixture("a64_aps2.so")
    view = jniviews.view_from_elf(raw, delta=0x10000)
    view._original_image_base = view._image_base  # the bases claim no rebase, the segments say 0x10000
    image, summary = adapter.relocation_overlay(view, adapter.image_from_view(view))
    assert summary.delta == 0x10000 and image.ptr(0x10000 + 0x84A8 + 16) == 0x10000 + 0x4484
    assert any("matches the file and is used" in note for note in summary.notes)
    agreeing = jniviews.view_from_elf(raw, delta=0x10000)
    _image, summary = adapter.relocation_overlay(agreeing, adapter.image_from_view(agreeing))
    assert summary.delta == 0x10000 and not any("matches the file" in note for note in summary.notes)
    bare = bn.BinaryView(b"\0" * 16, segments=[])
    info = adapter.parse_elf(lambda o, s: raw[o:o + s], len(raw))
    assert adapter.checked_delta(bare, adapter.image_from_view(bare), info, lambda o, s: b"") == (0, ())


def test_a_missing_tag_type_is_an_error_not_a_tag(monkeypatch):
    view, il, site, class_at = _registered_view()
    nmap = _mapped(view, None)
    monkeypatch.setattr(view, "create_tag_type", lambda name, icon: bn.TagType(name, icon))  # never registered
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert summary.tags == 0 and summary.errors == 3
    assert any("tag could not be added" in t for level, t, _g in bn.LOG if level == "warn")


def test_weak_unresolved_calls_are_not_commented():
    view, il, site, class_at = _registered_view()
    nmap = _mapped(view, None)
    import dataclasses

    from jni_natives.core.model import Unresolved
    nmap = dataclasses.replace(nmap, unresolved=(Unresolved(site, 0x4400, "table unknown (x)", (), True),
                                                 Unresolved(site + 4, 0x4400, "no method table at 0x10")))
    adapter.apply_map(view, nmap, adapter.ApplyOptions())
    comments = view.get_function_at(0x4400).comments
    assert "registration not resolved" not in comments.get(site, "")
    assert comments[site + 4] == "[jni-natives] registration not resolved: no method table at 0x10"


def test_an_env_slot_call_whose_table_is_computed_is_weak():
    view = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(view, 0x100, ("this",))
    il.call(il.env_fn("this", 215), [il.use("this", 0), il.const(1), il.use("this", 0), il.const(3)])
    calls, callers, unresolved = _calls(_onload(view))
    concrete, _notes = instantiate(calls, callers)
    nmap = build_map(adapter.image_from_view(view), (), concrete, unresolved)
    assert [u.weak for u in nmap.unresolved] == [True]


def test_mach_o_exports_are_decoded():
    view = bn.BinaryView(b"\0" * 0x100, view_type="Mach-O", arch=bn.Architecture("aarch64", 8))
    jniviews.define_symbols(view, [(bn.SymbolType.FunctionSymbol, 0x10, "_Java_com_example_Foo_bar"),
                                   (bn.SymbolType.FunctionSymbol, 0x20, "_JNI_OnLoad")])
    symbols = adapter.view_symbols(view)
    assert [(e.class_name, e.method) for e in symbols.exports] == [("com/example/Foo", "bar")]
    assert symbols.onload == [0x20]
    elf_view = bn.BinaryView(b"\0" * 0x100, view_type="ELF")
    jniviews.define_symbols(elf_view, [(bn.SymbolType.FunctionSymbol, 0x10, "_Java_com_example_Foo_bar")])
    assert adapter.view_symbols(elf_view).exports == []


def test_plain_rela_is_left_to_the_views_loader():
    raw = fixture("a64_plainrela.so")
    unapplied = jniviews.view_from_elf(raw)
    image, summary = adapter.relocation_overlay(unapplied, adapter.image_from_view(unapplied))
    assert [(s.kind, s.note) for s in summary.sources] == [("RELA", "left to the view's loader")]
    assert find_tables(image, adapter.scan_ranges(unapplied)).tables == ()
    loaded = jniviews.view_from_elf(raw, applied=("RELA",))  # what Binary Ninja's ELF loader does
    image, summary = adapter.relocation_overlay(loaded, adapter.image_from_view(loaded))
    (table,) = find_tables(image, adapter.scan_ranges(loaded)).tables
    assert table.address == 0x8558 and len(image.overlay or ()) == 0


@pytest.mark.parametrize("delta", [0, 0x100000])
def test_the_thumb2_fixture_creates_thumb_functions(delta):
    """armv7 code built with -mthumb (the NDK default): every fnPtr carries the Thumb bit."""
    view = jniviews.view_from_elf(fixture("arm_thumb_aps2.so"), delta=delta)
    nmap = _mapped(view, None)
    assert [(m.method, m.function, m.thumb) for m in sorted(nmap.methods, key=lambda m: m.function)] == [
        ("add", 0x12E0 + delta, True), ("echo", 0x12EA + delta, True), ("mix", 0x12F2 + delta, True)]
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert summary.functions_created == 3 and summary.errors == 0
    for address in (0x12E0, 0x12EA, 0x12F2):
        func = view.get_function_at(address + delta)
        assert func is not None and func.platform.name == "linux-thumb2"
        assert view.get_function_at(address + delta + 1) is None


@pytest.mark.parametrize("form", ["add", "struct"])
def test_env_returned_through_the_get_env_out_parameter(form):
    """The shape of the fixtures' JNI_OnLoad: ``GetEnv(vm, &env, ...)`` stores env in a stack variable whose
    address escaped (an aliased variable), the function table is loaded from it once, and both calls go
    through that table (``ldr r0,[sp,#4]; ldr r5,[r0]; ldr r2,[r5,#0x18]`` ... ``ldr r5,[r5,#0x35c]``)."""
    view = bn.BinaryView(b"\0" * 0x1000, arch=bn.Architecture("armv7", 4))
    il = jniviews.IL(view, 0x100, ("vm",))
    aliased = bn.MediumLevelILOperation.MLIL_VAR_ALIASED
    env = il.set("r0", bn.MediumLevelILInstruction(aliased, il.address, src=il.ssa("var_c", 1)))
    table = il.set("r5", il.load(il.use("r0", env.version)))

    def slot(offset):
        base = il.use("r5", table.version)
        if form == "struct":
            return il.load_struct(base, offset)
        return il.load(il.add(base, il.const(offset)))

    il.call(slot(6 * 4), [il.use("r0", env.version), il.const_ptr(0x500)], output="cls")
    again = bn.MediumLevelILInstruction(aliased, il.address, src=il.ssa("var_c", 2))
    site = il.call(slot(215 * 4), [again, il.use("cls"), il.const_ptr(0x600), il.const(3)])
    (call,), _callers, _u = _calls(_onload(view))
    assert (call.site, call.clazz, call.methods, call.count) == (site, FindClassArg(ConstArg(0x500)), ConstArg(0x600),
                                                                 ConstArg(3))


# --------------------------------------------------------------------------- long loops poll and report progress


def test_view_symbols_reads_each_function_symbol_once_and_polls():
    reads = []

    class Counting(bn.CoreSymbol):
        @property
        def raw_name(self):
            reads.append(self.address)
            return super().raw_name

    symbols = [Counting(bn.SymbolType.FunctionSymbol, 0x1000 + 4 * i, f"_ZN7helper{i}Ev", auto=True)
               for i in range(5000)]
    symbols += [Counting(bn.SymbolType.FunctionSymbol, 0x100, "Java_a_B_c", auto=True),
                Counting(bn.SymbolType.FunctionSymbol, 0x200, "jniRegisterNativeMethods", auto=True),
                Counting(bn.SymbolType.FunctionSymbol, 0x300, "JNI_OnLoad", auto=True)]
    imported = [bn.CoreSymbol(bn.SymbolType.ImportedFunctionSymbol, 0x400 + 4 * i, f"import{i}") for i in range(3000)]

    class View(bn.BinaryView):
        def get_symbols_of_type(self, sym_type, start=None, length=None, namespace=None):
            if sym_type == bn.SymbolType.FunctionSymbol:
                return list(symbols)
            return list(imported) if sym_type == bn.SymbolType.ImportedFunctionSymbol else []

    view = View(b"\0" * 16, arch=bn.Architecture("aarch64", 8))
    progress = []
    found = adapter.view_symbols(view, progress=progress.append, cancelled=lambda: False)
    assert [(e.address, e.class_name, e.method) for e in found.exports] == [(0x100, "a/B", "c")]
    assert found.onload == [0x300] and list(found.wrappers) == [0x200]
    assert sorted(reads) == sorted(s.address for s in symbols)  # read once, not again for the wrapper pass
    assert progress[-1] == f"Reading symbols ({4 * 1024}/{len(symbols)})" and len(progress) == 4
    with pytest.raises(AnalysisCancelled):
        adapter.view_symbols(view, cancelled=lambda: True)
    polls = []
    adapter.view_symbols(view, cancelled=lambda: polls.append(1) and False)
    assert len(polls) >= 2 * len(symbols) // adapter.SYMBOL_STEP + len(imported) // adapter.SYMBOL_STEP


def _large_table_map(count):
    """One table of ``count`` entries that share a name, a signature and a function (a record gives the class)."""
    from elfgen import table_image
    from jni_natives.core.model import RegistrationRecord

    image, table, _where = table_image([("m", "(I)V", 0x10)] * count, extra_strings=["a/B"])
    tables = find_tables(image, None).tables
    return build_map(image, tables, records=[RegistrationRecord(0x9000, "a/B", table)])


def test_one_large_table_is_applied_with_polls_and_progress():
    count = 2000
    nmap = _large_table_map(count)
    assert len(nmap.tables) == 1 and len(nmap.tables[0].entries) == count
    platform = bn.Platform("linux-aarch64", bn.Architecture("aarch64", 8))
    view = bn.BinaryView(b"\0" * 0x8000, platform=platform)
    progress = []
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions(), progress=progress.append)
    assert summary.data_refs == 3 * count and not summary.cancelled
    assert f"Applying (256/{count} table entries)" in progress and f"Applying (1792/{count} table entries)" in progress
    view = bn.BinaryView(b"\0" * 0x8000, platform=platform)
    seen = []

    def cancel():
        seen.append(len(view.data_refs))
        return len(seen) >= 2

    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions(), cancelled=cancel)
    assert summary.cancelled and summary.reverted and view.reverted == 1
    assert 0 < seen[-1] < 3 * count  # cancelled inside the table, not after all of it
    assert view.data_refs == [] and view.comments == {} and view.data_vars == {}


def test_unresolved_calls_are_commented_with_polls():
    import dataclasses

    from jni_natives.core.model import Unresolved

    view = bn.BinaryView(b"\0" * 0x1000)
    func = view.add_fake_function(0x400)
    nmap = build_map(adapter.image_from_view(view), ())
    nmap = dataclasses.replace(nmap, unresolved=tuple(Unresolved(0x400 + 4 * i, 0x400, "table unknown (x)")
                                                      for i in range(200)))
    calls = []
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions(),
                                cancelled=lambda: calls.append(1) or len(calls) >= 2)
    assert summary.cancelled and summary.reverted and func.comments == {}
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert summary.comments == 200 and not summary.cancelled


# --------------------------------------------------------------------------- limits are reported, reads can be cancelled


def test_large_segments_are_read_in_pieces_with_cancellation_and_progress(monkeypatch):
    data = bytes(range(256)) * 16
    view = bn.BinaryView(data, start=0x1000, segments=[
        bn.Segment(0x1000, len(data), bn.SegmentFlag.SegmentReadable)])
    whole = adapter.image_from_view(view)
    monkeypatch.setattr(adapter, "READ_CHUNK", 0x300)
    reads = []
    real = view.read

    def counting(addr, length):
        reads.append((addr, length))
        return real(addr, length)

    monkeypatch.setattr(view, "read", counting)
    messages = []
    pieces = adapter.image_from_view(view, progress=messages.append)
    assert [r.data for r in pieces.regions] == [r.data for r in whole.regions] == [data]
    assert len(reads) == 6 and max(length for _a, length in reads) == 0x300
    assert messages and messages[0].startswith("Reading the view")
    with pytest.raises(AnalysisCancelled):
        adapter.image_from_view(view, cancelled=lambda: True)
    polls = []

    def late():  # cancelled while the large segment is read
        polls.append(1)
        return len(polls) > 2

    with pytest.raises(AnalysisCancelled):
        adapter.image_from_view(view, cancelled=late)


def test_a_short_piece_ends_the_segment_as_one_read_would(monkeypatch):
    data = b"\x22" * 0x1000
    view = bn.BinaryView(data, start=0x1000, segments=[bn.Segment(0x1000, 0x2000, bn.SegmentFlag.SegmentReadable)])
    monkeypatch.setattr(adapter, "READ_CHUNK", 0x300)
    (region,) = adapter.image_from_view(view, max_bytes=0x4000).regions
    assert region.data == bytes(view.read(0x1000, 0x2000)) == data


def test_segments_past_the_image_limit_reach_the_notes():
    view = bn.BinaryView(b"\x11" * 0x300, start=0x1000, segments=[
        bn.Segment(0x1000, 0x100, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable),
        bn.Segment(0x1100, 0x200, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable)])
    notes = []
    adapter.image_from_view(view, max_bytes=0x120, notes=notes)
    assert notes == ["the view was read up to 0x120 bytes (the limit is 512 MiB and at most four times the file "
                     "plus 1 MiB); 1 segments past it were not read"]
    notes = []
    adapter.image_from_view(view, notes=notes)
    assert notes == []


def test_a_relocation_source_cut_short_is_logged(monkeypatch):
    view, _raw = a64_view()
    image = adapter.image_from_view(view)
    real = adapter.overlay_for_elf

    def cut(*args, **kwargs):
        overlay, summary = real(*args, **kwargs)
        note = "APS2 RELA: truncated (at 0x10); only the first 3 relocations were decoded"
        return overlay, adapter.RelocSummary(summary.sources, summary.delta, summary.notes + (note,))

    monkeypatch.setattr(adapter, "overlay_for_elf", cut)
    _image, summary = adapter.relocation_overlay(view, image)
    assert summary.notes[-1].endswith("relocations were decoded")
    assert any(level == "warn" and t.endswith("only the first 3 relocations were decoded") for level, t, _g in bn.LOG)


def test_candidate_limits_are_logged_and_noted(monkeypatch):
    view, raw = a64_view()
    image, _summary = adapter.relocation_overlay(view, adapter.image_from_view(view))
    tables = find_tables(image, adapter.scan_ranges(view)).tables
    referencing = view.add_fake_function(0x4400)
    view.add_code_ref(0x4404, 0x84A8 + 8, 0x4400)
    for start in (0x4420, 0x4424, 0x4428):
        view.add_fake_function(start)
    referencing.callees = [0x4420, 0x4424, 0x4428]
    onload = view.add_fake_function(0x4440)
    onload.callees = [0x4420, 0x4424, 0x4428]
    monkeypatch.setattr(adapter, "ONLOAD_FUNCTIONS", 2)
    monkeypatch.setattr(adapter, "MAX_CANDIDATES", 2)
    notes = []
    found = adapter.candidate_functions(view, tables, adapter.ViewSymbols([], [0x4440], {}), notes=notes)
    assert len(found) == 2
    assert any("more functions that may register native methods were not read" in n for n in notes), notes
    assert any("JNI_OnLoad was followed through 2 functions" in n for n in notes)
    assert any("functions call more than 2 functions" in n for n in notes)
    warned = [t for level, t, _g in bn.LOG if level == "warn"]
    assert all(note in warned for note in notes)
    # without a limit reached there is no note
    monkeypatch.setattr(adapter, "ONLOAD_FUNCTIONS", 256)
    monkeypatch.setattr(adapter, "MAX_CANDIDATES", 4096)
    notes = []
    adapter.candidate_functions(view, tables, adapter.ViewSymbols([], [0x4440], {}), notes=notes)
    assert notes == []


def _helper_with_callers(count):
    view = bn.BinaryView(b"\x00" * 0x4000)
    helper = jniviews.IL(view, 0x100, ("env", "methods"))
    helper.call(helper.env_fn("env", 215), [helper.use("env", 0), helper.const(0), helper.use("methods", 0),
                                            helper.const(1)])
    for index in range(count):
        caller = jniviews.IL(view, 0x400 + 0x100 * index, ("env",))
        site = caller.call(caller.const_ptr(0x100), [caller.use("env", 0), caller.const_ptr(0xA00 + index)])
        view.add_code_ref(site, 0x100, caller.func.start)
    return view


def test_reference_and_caller_limits_are_noted(monkeypatch):
    view = _helper_with_callers(5)
    monkeypatch.setattr(adapter, "MAX_REFS", 2)
    notes = []
    _calls_found, callers, _u = adapter.registration_calls(view, (), adapter.ViewSymbols(),
                                                           functions=[view.get_function_at(0x100)], notes=notes)
    assert len(callers[0x100]) == 2 and notes == ["1 helpers have more than 2 references; only the first 2 of each "
                                                  "were read"]
    monkeypatch.setattr(adapter, "MAX_REFS", 1024)
    monkeypatch.setattr(adapter, "MAX_CALLERS", 3)
    notes = []
    _calls_found, callers, _u = adapter.registration_calls(view, (), adapter.ViewSymbols(),
                                                           functions=[view.get_function_at(0x100)], notes=notes)
    assert len(callers[0x100]) == 3 and notes == ["1 helpers have more than 3 callers; only the first 3 of each "
                                                  "were followed"]
    monkeypatch.setattr(adapter, "MAX_CALLERS", 5)  # exactly the limit: nothing is left out
    notes = []
    _calls_found, callers, _u = adapter.registration_calls(view, (), adapter.ViewSymbols(),
                                                           functions=[view.get_function_at(0x100)], notes=notes)
    assert len(callers[0x100]) == 5 and notes == []


def test_callers_of_polls_cancellation():
    view = _helper_with_callers(3)
    evaluator = adapter._Evaluator(view, {})
    with pytest.raises(AnalysisCancelled):
        adapter.callers_of(view, evaluator, 0x100, lambda: True)
    assert len(adapter.callers_of(view, evaluator, 0x100)) == 3


def test_callees_past_the_limit_cut_only_when_one_more_is_a_function():
    view = bn.BinaryView(b"\0" * 0x1000)
    for start in (0x200, 0x300, 0x400):
        view.add_fake_function(start)
    func = view.add_fake_function(0x100)
    func.callees = [0x200, 0x300, 0x900, 0x904]  # the addresses left are not functions
    cut = set()
    assert [c.start for c in adapter._callees(view, func, 2, cut)] == [0x200, 0x300]
    assert cut == set()
    func.callees = [0x200, 0x300, 0x900, 0x400]  # one more function is left out
    assert [c.start for c in adapter._callees(view, func, 2, cut)] == [0x200, 0x300]
    assert cut == {0x100}


def test_a_caller_past_the_caller_limit_whose_il_fails_is_not_listed(monkeypatch):
    view = _helper_with_callers(3)
    broken = view.add_fake_function(0x900)
    broken.mlil_error = RuntimeError("no IL")
    view.add_code_ref(0x904, 0x100, 0x900)
    monkeypatch.setattr(adapter, "MAX_CALLERS", 3)
    notes = []
    _calls_found, callers, unresolved = adapter.registration_calls(
        view, (), adapter.ViewSymbols(), functions=[view.get_function_at(0x100)], notes=notes)
    assert len(callers[0x100]) == 3 and unresolved == [] and notes == []
    # the probe leaves no trace: a later read that is followed still records the failure
    evaluator = adapter._Evaluator(view, {})
    assert len(adapter.callers_of(view, evaluator, 0x100)) == 3 and evaluator.failed == {}
    monkeypatch.setattr(adapter, "MAX_CALLERS", 5)
    assert len(adapter.callers_of(view, evaluator, 0x100)) == 3
    assert evaluator.failed == {0x900: "no IL"}


def test_progress_is_told_before_each_piece_of_a_large_segment(monkeypatch):
    data = bytes(range(256)) * 16
    view = bn.BinaryView(data, start=0x1000, segments=[
        bn.Segment(0x1000, len(data), bn.SegmentFlag.SegmentReadable)])
    monkeypatch.setattr(adapter, "READ_CHUNK", 0x300)
    messages = []
    adapter.image_from_view(view, max_bytes=0x1000 << 20, progress=messages.append)
    assert len(messages) == 6  # one before each of the 6 pieces, not one for the segment
    assert all(m == "Reading the view (0 of at most 4096 MiB)" for m in messages)
    monkeypatch.setattr(adapter, "READ_CHUNK", 0x80000)  # MiB counts grow with the bytes read so far
    view = bn.BinaryView(b"\x33" * (3 << 20), start=0x1000, segments=[
        bn.Segment(0x1000, 3 << 20, bn.SegmentFlag.SegmentReadable)])
    messages = []
    adapter.image_from_view(view, max_bytes=8 << 20, progress=messages.append)
    assert [m.split("(")[1].split(" ")[0] for m in messages] == ["0", "0", "1", "1", "2", "2"]


def test_functions_whose_il_fails_are_listed_as_weak_unresolved(monkeypatch):
    view = bn.BinaryView(b"\0" * 0x1000)
    broken = view.add_fake_function(0x100)
    broken.mlil_error = RuntimeError("no IL")
    notes = []
    calls, _c, unresolved = adapter.registration_calls(view, (), adapter.ViewSymbols(), functions=[broken],
                                                       notes=notes)
    assert calls == [] and len(unresolved) == 1
    (item,) = unresolved
    assert (item.site, item.function, item.weak) == (0x100, 0x100, True)
    assert item.reason == "the IL of the function could not be read (no IL)"
    assert notes == ["the IL of 1 functions could not be read; they are listed as unresolved"]
    # an exception outside the IL read is listed the same way
    other = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(other, 0x200, ("env",))
    il.call(il.env_fn("env", 215), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])

    def explode(self, func):
        raise RuntimeError("bad IL")

    monkeypatch.setattr(adapter._Evaluator, "registrations", explode)
    _calls_found, _c, unresolved = adapter.registration_calls(other, (), adapter.ViewSymbols(),
                                                              functions=[other.get_function_at(0x200)])
    assert [(u.site, u.weak) for u in unresolved] == [(0x200, True)] and "bad IL" in unresolved[0].reason


def test_weak_unresolved_functions_get_no_comment():
    view = bn.BinaryView(b"\0" * 0x1000)
    broken = view.add_fake_function(0x100)
    broken.mlil_error = RuntimeError("no IL")
    _calls_found, _c, unresolved = adapter.registration_calls(view, (), adapter.ViewSymbols(), functions=[broken])
    nmap = build_map(adapter.image_from_view(view), (), (), unresolved)
    assert len(nmap.unresolved) == 1
    summary = adapter.apply_map(view, nmap, adapter.ApplyOptions())
    assert summary.comments == 0 and broken.comments == {}


def test_il_read_limit_is_noted(monkeypatch):
    view = bn.BinaryView(b"\0" * 0x1000)
    il = jniviews.IL(view, 0x200, ("env",))
    il.call(il.env_fn("env", 215), [il.use("env", 0), il.const(1), il.const(2), il.const(3)])
    monkeypatch.setattr(adapter, "MAX_IL_INSTRUCTIONS", 0)
    notes = []
    adapter.registration_calls(view, (), adapter.ViewSymbols(), functions=[view.get_function_at(0x200)],
                               notes=notes)
    assert notes == ["the IL of 1 functions was read up to 0 instructions each; registration calls after that were "
                     "not read"]
