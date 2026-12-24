from __future__ import annotations

import os

import pytest

from elfgen import CODE, DATA, table_image
from jni_natives.core import bind
from jni_natives.core.memory import RelocOverlay
from jni_natives.core.model import (CallerArgs, ConcreteCall, ConstArg, ExportName, FindClassArg, LoadArg,
                                    ParamArg, RegisterCall, RegistrationRecord, UnknownArg, Unresolved)
from jni_natives.core.scan import find_tables

THREE = [("add", "(II)I", 0x10), ("echo", "(Ljava/lang/String;)Ljava/lang/String;", 0x20), ("mix", "(JD)J", 0x30)]
CLASS = "com/example/jni/Native"


@pytest.fixture
def setup():
    image, table, where = table_image(THREE, extra_strings=[CLASS, "other/Cls", "bad name"], trailing=[0])
    return image, table, where, find_tables(image, None).tables


def _call(clazz, methods, count, *, as_string=False, site=0x500, function=0x400, chain=()):
    return ConcreteCall(site, function, "RegisterNatives (JNIEnv slot 215)", clazz, methods, count, as_string, chain)


# --------------------------------------------------------------------------- instantiate


def test_calls_without_parameters_pass_through():
    call = RegisterCall(0x500, 0x400, "env", FindClassArg(ConstArg(1)), ConstArg(2), ConstArg(3))
    (concrete,), notes = bind.instantiate([call], {})
    assert (concrete.clazz, concrete.methods, concrete.count, concrete.chain) == (call.clazz, ConstArg(2),
                                                                                  ConstArg(3), ())
    assert notes == ()


def test_each_caller_of_a_helper_keeps_its_class_and_table_together():
    helper = RegisterCall(0x500, 0x400, "jniRegisterNativeMethods", ParamArg(1), ParamArg(2), ParamArg(3), True)
    callers = {0x400: [CallerArgs(0x610, 0x600, (UnknownArg("env"), ConstArg(0xA), ConstArg(0xB), ConstArg(2))),
                       CallerArgs(0x710, 0x700, (UnknownArg("env"), ConstArg(0xC), ConstArg(0xD), ConstArg(5)))]}
    concrete, _notes = bind.instantiate([helper], callers)
    assert [(c.clazz, c.methods, c.count, c.chain, c.class_is_string) for c in concrete] == [
        (ConstArg(0xA), ConstArg(0xB), ConstArg(2), (0x610,), True),
        (ConstArg(0xC), ConstArg(0xD), ConstArg(5), (0x710,), True)]


def test_two_levels_up_and_no_further():
    helper = RegisterCall(0x500, 0x400, "env", FindClassArg(ParamArg(1)), ParamArg(2), ConstArg(3))
    callers = {0x400: [CallerArgs(0x610, 0x600, (UnknownArg("env"), ParamArg(0), ParamArg(1)))],
               0x600: [CallerArgs(0x710, 0x700, (ConstArg(0x11), ConstArg(0x22)))]}
    (concrete,), _notes = bind.instantiate([helper], callers)
    assert concrete.clazz == FindClassArg(ConstArg(0x11)) and concrete.methods == ConstArg(0x22)
    assert concrete.chain == (0x610, 0x710)
    deeper = dict(callers)
    deeper[0x600] = [CallerArgs(0x710, 0x700, (ParamArg(0), ParamArg(1)))]
    deeper[0x700] = [CallerArgs(0x810, 0x800, (ConstArg(1), ConstArg(2)))]
    (concrete,), _notes = bind.instantiate([helper], deeper)
    assert isinstance(concrete.clazz, FindClassArg) and "followed 2 callers up" in concrete.clazz.name.reason
    assert "followed 2 callers up" in concrete.methods.reason


def test_parameters_without_callers_or_arguments_become_unknown():
    helper = RegisterCall(0x500, 0x400, "env", ParamArg(1), ParamArg(2), ParamArg(9))
    (alone,), _notes = bind.instantiate([helper], {})
    assert "no known callers" in alone.clazz.reason and "no known callers" in alone.count.reason
    (short,), _notes = bind.instantiate([helper], {0x400: [CallerArgs(0x610, 0x600, (ConstArg(0), ConstArg(1),
                                                                                      ConstArg(2)))]})
    assert short.clazz == ConstArg(1) and short.methods == ConstArg(2)
    assert short.count == UnknownArg("the caller passes no argument 9")


def test_caller_and_instance_caps(monkeypatch):
    helper = RegisterCall(0x500, 0x400, "env", ParamArg(1), ConstArg(2), ConstArg(3))
    callers = {0x400: [CallerArgs(0x1000 + i, 0x600, (ConstArg(0), ConstArg(i))) for i in range(100)]}
    concrete, _notes = bind.instantiate([helper], callers)
    assert len(concrete) == bind.MAX_CALLERS
    assert len(bind.instantiate([helper], callers, max_callers=3)[0]) == 3
    monkeypatch.setattr(bind, "MAX_INSTANCES", 5)
    concrete, notes = bind.instantiate([helper], callers)
    assert len(concrete) == 5 and "stopped after 5" in notes[0]


def test_substitute_unwraps_find_class_layers():
    assert bind.substitute(FindClassArg(ParamArg(0)), [ConstArg(7)]) == FindClassArg(ConstArg(7))
    assert bind.substitute(LoadArg(4), [ConstArg(7)]) == LoadArg(4)
    deep = ParamArg(0)
    for _ in range(100):
        deep = FindClassArg(deep)
    layers, inner = bind._unwrap(deep)
    assert layers == bind.MAX_ARG_DEPTH and isinstance(inner, UnknownArg)


# --------------------------------------------------------------------------- classes


def test_resolve_class_from_strings_and_find_class(setup):
    image, _table, where, _tables = setup
    assert bind.resolve_class(FindClassArg(ConstArg(where[CLASS])), image) == (
        CLASS, f"FindClass(string at {where[CLASS]:#x})")
    assert bind.resolve_class(ConstArg(where[CLASS]), image, True)[0] == CLASS
    assert bind.resolve_class(ConstArg(where["bad name"]), image, True) == (
        None, f"no class name string at {where['bad name']:#x}")
    assert bind.resolve_class(FindClassArg(ConstArg(where["bad name"])), image)[0] is None


def test_resolve_class_through_a_data_slot_and_the_overlay(setup):
    image, _table, where, _tables = setup
    slot = DATA + 9 * 8  # the trailing zero slot
    assert bind.resolve_class(FindClassArg(LoadArg(slot)), image)[0] is None
    overlaid = image.with_overlay(RelocOverlay([(slot, where["other/Cls"])], ptrsize=8))
    name, source = bind.resolve_class(FindClassArg(LoadArg(slot)), overlaid)
    assert name == "other/Cls" and source == f"FindClass(string pointer at {slot:#x})"
    assert "not readable" in bind.resolve_class(LoadArg(0x99999), image, True)[1]


@pytest.mark.parametrize("arg, reason", [
    (ConstArg(5), "a constant jclass value"),
    (LoadArg(0x40), "a jclass loaded from 0x40"),
    (ParamArg(1), "jclass argument 1 of the caller"),
    (UnknownArg("a class from GetObjectClass"), "a class from GetObjectClass"),
    (FindClassArg(FindClassArg(ConstArg(1))), "FindClass of a class value"),
    (FindClassArg(UnknownArg("decrypted")), "decrypted"),
    (FindClassArg(ParamArg(2)), "argument 2 of the caller"),
    ("junk", "unknown class"),
])
def test_unknown_classes_say_why(setup, arg, reason):
    image = setup[0]
    assert bind.resolve_class(arg, image) == (None, reason)


def test_class_string_arguments_that_are_not_strings(setup):
    image = setup[0]
    assert bind.resolve_class(FindClassArg(ConstArg(1)), image, True) == (None, "not a constant class name")


# --------------------------------------------------------------------------- tables


def test_resolve_table_from_scanned_entries(setup):
    image, table, _where, tables = setup
    index = bind._entry_index(tables)
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ConstArg(3)), index, image)
    assert len(found.entries) == 3 and note == ""
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ConstArg(2)), index, image)
    assert [e.name for e in found.entries] == ["add", "echo"]
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table + 24), ConstArg(9)), index, image)
    assert [e.name for e in found.entries] == ["echo", "mix"] and "clipped to the 2 entries" in note
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), UnknownArg("n")), index, image)
    assert len(found.entries) == 3 and note == "count unknown (n); used the 3 scanned entries"
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ConstArg(-1)), index, image)
    assert "is not positive" in note and len(found.entries) == 3
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ParamArg(0)), index, image)
    assert "count is not a constant" in note


def test_resolve_table_parses_tables_the_scan_did_not_keep(setup):
    image, table, _where, _tables = setup
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table + 24), ConstArg(2)), {}, image)
    assert found.origin == "call" and len(found.entries) == 2 and note == ""
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ConstArg(5000)), {}, image)
    assert len(found.entries) == 3 and note == "count 5000 clipped to 3"
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), UnknownArg("n")), {}, image)
    assert len(found.entries) == 3 and "used the 3 valid entries" in note
    missing, reason = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ConstArg(4)), {}, image)
    assert missing is None and reason.startswith(f"no method table at {table:#x}")


def test_resolve_table_says_when_a_parse_without_a_count_hits_the_entry_cap():
    many = [("m", "()V", 0x10)] * (bind.MAX_CALL_ENTRIES + 4)
    image, table, _where = table_image(many, trailing=[0])
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), UnknownArg("n")), {}, image)
    assert len(found.entries) == bind.MAX_CALL_ENTRIES
    assert note == (f"count unknown (n); at least {bind.MAX_CALL_ENTRIES} valid entries; read up to the "
                    f"{bind.MAX_CALL_ENTRIES}-entry limit")
    assert "used the" not in note
    big = bind.MAX_CALL_ENTRIES + 100
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ConstArg(big)), {}, image)
    assert len(found.entries) == bind.MAX_CALL_ENTRIES
    assert note == (f"count {big} clipped to at least {bind.MAX_CALL_ENTRIES} valid entries; read up to the "
                    f"{bind.MAX_CALL_ENTRIES}-entry limit")
    # a run that ends below the cap still reports its exact length
    image, table, _where = table_image(many[:5], trailing=[0])
    found, note = bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), UnknownArg("n")), {}, image)
    assert len(found.entries) == 5 and note == "count unknown (n); used the 5 valid entries found"


@pytest.mark.parametrize("methods, reason", [
    (UnknownArg("computed"), "table unknown (computed)"),
    (ParamArg(2), "table is not a constant"),
    (FindClassArg(ConstArg(1)), "table is not a constant"),
    (LoadArg(0x99999), "the table pointer at 0x99999 is not readable"),
])
def test_unknown_tables_say_why(setup, methods, reason):
    image = setup[0]
    assert bind.resolve_table(_call(UnknownArg("x"), methods, ConstArg(1)), {}, image) == (None, reason)


def test_table_pointer_loaded_from_data(setup):
    image, table, _where, tables = setup
    slot = DATA + 9 * 8
    overlaid = image.with_overlay(RelocOverlay([(slot, table)], ptrsize=8))
    found, _note = bind.resolve_table(_call(UnknownArg("x"), LoadArg(slot), ConstArg(3)),
                                      bind._entry_index(tables), overlaid)
    assert found.address == table


# --------------------------------------------------------------------------- the map


def test_build_map_with_a_resolved_registration(setup):
    image, table, where, tables = setup
    call = _call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(3))
    nmap = bind.build_map(image, tables, [call])
    assert [(m.class_name, m.method, m.jni_name, m.origin) for m in nmap.methods] == [
        (CLASS, "add", "Java_com_example_jni_Native_add", "call"),
        (CLASS, "echo", "Java_com_example_jni_Native_echo", "call"),
        (CLASS, "mix", "Java_com_example_jni_Native_mix", "call")]
    assert nmap.methods[0].prototype.render("f") == "jint f(JNIEnv* env, jobject obj, jint arg1, jint arg2)"
    (reg,) = nmap.registrations
    assert (reg.class_name, reg.table, reg.count, reg.site) == (CLASS, table, 3, 0x500)
    assert nmap.unresolved == () and nmap.conflicts == ()


def test_unregistered_tables_keep_an_unknown_class_unless_a_record_names_it(setup):
    image, table, where, tables = setup
    nmap = bind.build_map(image, tables)
    assert {m.class_name for m in nmap.methods} == {None} and {m.origin for m in nmap.methods} == {"scan"}
    assert all(m.jni_name is None for m in nmap.methods)
    record = RegistrationRecord(0x9000, "other/Cls", table)
    nmap = bind.build_map(image, tables, records=[record])
    assert {(m.class_name, m.origin, m.class_source) for m in nmap.methods} == {
        ("other/Cls", "record", "inferred from a data record")}
    call = _call(UnknownArg("decrypted at run time"), ConstArg(table), ConstArg(3))
    nmap = bind.build_map(image, tables, [call], records=[record])
    assert {m.class_source for m in nmap.methods} == {"inferred from a data record (decrypted at run time)"}


def test_a_known_class_replaces_the_unknown_one_for_the_same_entry(setup):
    image, table, where, tables = setup
    calls = [_call(UnknownArg("dynamic"), ConstArg(table), ConstArg(3), site=0x500),
             _call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(1), site=0x600)]
    nmap = bind.build_map(image, tables, calls)
    assert [(m.method, m.class_name) for m in nmap.methods] == [("add", CLASS), ("echo", None), ("mix", None)]
    assert len(nmap.registrations) == 2


def test_duplicate_calls_are_reported_once_and_unresolved_calls_are_kept(setup):
    image, table, where, tables = setup
    call = _call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(3))
    lost = Unresolved(0x900, 0x400, "table unknown (x)")
    nmap = bind.build_map(image, tables, [call, call, _call(UnknownArg("x"), UnknownArg("y"), ConstArg(1))],
                          unresolved=[lost], notes=["a note"])
    assert len(nmap.registrations) == 1 and nmap.unresolved[0] == lost
    assert nmap.unresolved[1].reason == "table unknown (y)" and nmap.notes == ("a note",)


def test_tables_found_through_a_call_are_added(setup):
    image, table, where, _tables = setup
    nmap = bind.build_map(image, [], [_call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(2))])
    assert [(t.address, t.origin, len(t.entries)) for t in nmap.tables] == [(table, "call", 2)]


def test_overloads_get_long_names(setup):
    image, _table, where, _tables = setup
    image, table, where = table_image([("f", "(I)V", 0x10), ("f", "(J)V", 0x20), ("g", "()V", 0x30)],
                                      extra_strings=[CLASS])
    nmap = bind.build_map(image, find_tables(image, None).tables,
                          [_call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(3))])
    assert [m.jni_name for m in nmap.methods] == ["Java_com_example_jni_Native_f__I",
                                                  "Java_com_example_jni_Native_f__J",
                                                  "Java_com_example_jni_Native_g"]


def test_shared_functions_are_marked_and_keep_one_prototype_only_when_signatures_agree():
    image, table, where = table_image([("a", "(I)V", 0x10), ("b", "(I)V", 0x10), ("c", "(J)V", 0x20),
                                       ("d", "()J", 0x20)], extra_strings=[CLASS])
    call = _call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(4))
    nmap = bind.build_map(image, find_tables(image, None).tables, [call])
    by_name = {m.method: m for m in nmap.methods}
    assert by_name["a"].shared and by_name["b"].shared and by_name["a"].prototype is not None
    assert by_name["c"].shared and by_name["c"].prototype is None and by_name["d"].prototype is None
    assert nmap.conflicts == ((CODE + 0x20, (f"{CLASS}.c(J)V", f"{CLASS}.d()J")),)


def test_external_targets_are_marked(setup):
    image, table, where, tables = setup
    nmap = bind.build_map(image, tables, is_external=lambda addr: addr == CODE + 0x20)
    assert [m.external for m in nmap.methods] == [False, True, False]


def test_exports(setup):
    image, table, where, tables = setup
    call = _call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(3))
    same = ExportName("Java_com_example_jni_Native_add", CODE + 0x10, CLASS, "add")
    other = ExportName("Java_com_example_jni_Native_echo", 0x7000, CLASS, "echo")
    longname = ExportName("Java_x_Y_z__ILjava_lang_String_2", 0x7100, "x/Y", "z", "ILjava/lang/String;")
    short = ExportName("Java_x_Y_w", 0x7200, "x/Y", "w")
    broken = ExportName("Java_x_Y_v__Q", 0x7300, "x/Y", "v", "Q")
    nmap = bind.build_map(image, tables, [call], exports=[same, other, longname, short, broken])
    exported = {m.function: m for m in nmap.methods if m.origin == "export"}
    assert set(exported) == {0x7000, 0x7100, 0x7200, 0x7300}
    assert exported[0x7000].signature == "(Ljava/lang/String;)Ljava/lang/String;"
    assert exported[0x7000].prototype.render("f") == "jstring f(JNIEnv* env, jobject obj, jstring arg1)"
    assert exported[0x7100].prototype.ret == "" and exported[0x7100].signature is None
    assert exported[0x7100].prototype.render("f", "jint") == "jint f(JNIEnv* env, jobject obj, jint arg1, jstring arg2)"
    assert exported[0x7200].prototype is None and exported[0x7300].prototype is None
    assert exported[0x7000].jni_name == "Java_com_example_jni_Native_echo"
    assert len(nmap.conflicts) == 1 and "is registered to" in nmap.conflicts[0][1][0]
    assert nmap.exports == (same, other, longname, short, broken)


def test_a_long_export_name_makes_a_registered_method_overloaded(setup):
    image, table, where, tables = setup
    call = _call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(3))
    export = ExportName("Java_com_example_jni_Native_add__J", 0x7000, CLASS, "add", "J")
    nmap = bind.build_map(image, tables, [call], exports=[export])
    add = next(m for m in nmap.methods if m.method == "add" and m.origin == "call")
    assert add.jni_name == "Java_com_example_jni_Native_add__II"


def test_parse_signature():
    assert bind.parse_signature("(I)V").params == ("I",) and bind.parse_signature("(") is None


def test_a_thumb_table_maps_thumb_functions():
    image, table, where = table_image([("a", "(I)V", 0x11)], ptrsize=4, thumb=True, extra_strings=[CLASS])
    nmap = bind.build_map(image, find_tables(image, None).tables, ptrsize=4)
    assert nmap.methods[0].thumb and nmap.methods[0].function == CODE + 0x10


def test_fast_native_signatures_are_reported():
    image, table, where = table_image([("a", "!(I)V", 0x10)])
    (method,) = bind.build_map(image, find_tables(image, None).tables).methods
    assert method.fast and method.prototype.render("f") == "void f(JNIEnv* env, jobject obj, jint arg1)"


def test_counts_that_do_not_fit_in_a_jint():
    image, table, where = table_image(THREE, extra_strings=[CLASS])
    tables = find_tables(image, None).tables
    nmap = bind.build_map(image, tables, [_call(UnknownArg("c"), ConstArg(table), ConstArg(0x1_0000_0002))])
    assert nmap.registrations[0].count == 2  # a jint count: the upper bits a register may hold are ignored
    nmap = bind.build_map(image, tables, [_call(UnknownArg("c"), ConstArg(table), ConstArg(0x8000_0000))])
    assert nmap.registrations[0].count == 3 and "is not positive" in nmap.registrations[0].note


# ---------------------------------------------------------------------------
# Crafted inputs with quadratic cost

#: A CPU-time algorithmic-regression guard (time.process_time), not a benchmark: it catches the quadratic
#: behaviour these tests guard against, and load from other processes does not count against it.
LOOSE_SECONDS = 15.0
PERF = bool(os.environ.get("JNI_NATIVES_PERF"))  # opt-in: elapsed-time assertions only run when set


def test_a_table_many_calls_name_is_parsed_once(setup, monkeypatch):
    image, table, where, _tables = setup
    parsed = []
    real = bind.parse_table_at

    def counting(*args, **kwargs):
        parsed.append(args[1:3])
        return real(*args, **kwargs)

    monkeypatch.setattr(bind, "parse_table_at", counting)
    calls = [_call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(3), site=0x500 + i)
             for i in range(50)]
    calls += [_call(UnknownArg("x"), ConstArg(table + 24), ConstArg(4), site=0x900 + i) for i in range(50)]
    nmap = bind.build_map(image, (), calls)  # no scanned tables: every call parses
    assert sorted(set(parsed)) == [(table, 3), (table + 24, 4)] and len(parsed) == 2
    assert len(nmap.registrations) == 50 and len(nmap.unresolved) == 50


def test_build_map_polls_cancellation(setup):
    from jni_natives.core.errors import AnalysisCancelled

    image, table, where, tables = setup
    calls = [_call(UnknownArg("x"), ConstArg(table), ConstArg(1), site=i) for i in range(10)]
    seen = []
    with pytest.raises(AnalysisCancelled):
        bind.build_map(image, tables, calls, should_cancel=lambda: seen.append(1) or len(seen) > 4)
    assert len(seen) == 5


def test_registered_entries_are_capped_with_a_note(setup, monkeypatch):
    image, table, where, tables = setup
    monkeypatch.setattr(bind, "MAX_REGISTERED_ENTRIES", 7)
    calls = [_call(UnknownArg("x"), ConstArg(table), ConstArg(3), site=i) for i in range(5)]
    nmap = bind.build_map(image, tables, calls)
    assert len(nmap.registrations) == 2 and any("up to 7 table entries" in note for note in nmap.notes)


def test_exports_against_many_methods_give_one_conflict_each():
    import time

    rows = [("m", f"({'I' * (i % 50)}J)V", 0x10 + 4 * (i % 200)) for i in range(2000)]
    image, table, where = table_image(rows, extra_strings=["a/Bcdefghij"])
    tables = find_tables(image, None).tables
    record = RegistrationRecord(0x9000, "a/Bcdefghij", table)
    # one class spelled many ways (the _0xxxx escape): every export decodes to a/Bcdefghij.m
    exports = [ExportName(f"Java_a_{i:04d}_m", 0x7000 + 4 * i, "a/Bcdefghij", "m") for i in range(500)]
    exports += [ExportName("Java_a_dup_m", 0x7000, "a/Bcdefghij", "m")] * 100  # the same export again
    start = time.process_time()
    nmap = bind.build_map(image, tables, records=[record], exports=exports)
    if PERF:
        assert time.process_time() - start < LOOSE_SECONDS
    assert len(nmap.conflicts) == 500  # one per distinct export (the 600 exports name 500)
    text = dict(nmap.conflicts)[0x7000][0]
    assert text.startswith("Java_a_0000_m is exported at 0x7000, but a/Bcdefghij.m(") and text.endswith(
        f"(and {2000 - bind.CONFLICT_EXAMPLES} more)") and text.count("is registered to") == bind.CONFLICT_EXAMPLES
    assert sum(1 for m in nmap.methods if m.origin == "export") == 500


def test_conflicts_are_capped_with_a_note(setup, monkeypatch):
    image, table, where, tables = setup
    monkeypatch.setattr(bind, "MAX_CONFLICTS", 2)
    call = _call(FindClassArg(ConstArg(where[CLASS])), ConstArg(table), ConstArg(3))
    exports = [ExportName(f"Java_x{i}", 0x7000 + i, CLASS, "add") for i in range(5)]
    nmap = bind.build_map(image, tables, [call], exports=exports)
    assert len(nmap.conflicts) == 2 and "only the first 2 conflicts are listed (3 more)" in nmap.notes


def test_unresolved_slot_calls_without_a_constant_table_are_weak(setup):
    image, table, where, tables = setup
    calls = [_call(UnknownArg("c"), UnknownArg("computed"), ConstArg(1), site=1),
             _call(UnknownArg("c"), ConstArg(0x99999), ConstArg(1), site=2),
             ConcreteCall(3, 0x400, "jniRegisterNativeMethods", UnknownArg("c"), UnknownArg("computed"),
                          ConstArg(1), True)]
    nmap = bind.build_map(image, tables, calls)
    assert [(u.site, u.weak) for u in nmap.unresolved] == [(1, True), (2, False), (3, False)]


def test_resolve_helpers_work_without_a_cache(setup):
    image, table, where, tables = setup
    assert bind.resolve_table(_call(UnknownArg("x"), ConstArg(table), ConstArg(2)), {}, image)[0] is not None
    assert bind.resolve_class(ConstArg(where[CLASS]), image, True)[0] == CLASS


# --------------------------------------------------------------------------- records over a run of several tables

TWO_TABLES = [("initA", "()V", 0x10), ("runA", "(I)I", 0x20), ("initB", "(J)V", 0x30),
              ("runB", "(Ljava/lang/String;)V", 0x40)]


def _two_tables(record_slots, *, big_endian=False):
    """gMethodsA (two entries) right before gMethodsB (two entries), and a records region at 0x9000 made of
    ``record_slots(where)`` (pointer-sized values)."""
    import struct

    from jni_natives.core.memory import MemoryImage, Region

    image, table, where = table_image(TWO_TABLES, extra_strings=["com/a/A", "com/b/B"], big_endian=big_endian)
    fmt = (">" if big_endian else "<") + "Q"
    records = Region(0x9000, b"".join(struct.pack(fmt, value) for value in record_slots(where, table)), "rec",
                     True, True)
    return MemoryImage(list(image.regions) + [records], ptrsize=8, big_endian=big_endian), table


def _classes(image, tables, records):
    nmap = bind.build_map(image, tables, records=records)
    return [(m.method, m.class_name, m.jni_name, m.origin) for m in nmap.methods]


@pytest.mark.parametrize("with_counts", [True, False])
def test_records_of_adjacent_tables_give_each_table_its_own_class(with_counts):
    """Two tables back to back are one scanned run; each record names the class of its own table."""
    from jni_natives.core.scan import find_registration_records

    def slots(where, table):
        first = [where["com/a/A"], table] + ([2] if with_counts else [])
        return first + [where["com/b/B"], table + 48] + ([2] if with_counts else [])

    image, table = _two_tables(slots)
    tables = find_tables(image, None).tables
    assert [(t.address, len(t.entries)) for t in tables] == [(table, 4)]  # one run
    records = find_registration_records(image, None, [e.address for t in tables for e in t.entries])
    assert [(r.class_name, r.table) for r in records] == [("com/a/A", table), ("com/b/B", table + 48)]
    assert _classes(image, tables, records) == [
        ("initA", "com/a/A", "Java_com_a_A_initA", "record"), ("runA", "com/a/A", "Java_com_a_A_runA", "record"),
        ("initB", "com/b/B", "Java_com_b_B_initB", "record"), ("runB", "com/b/B", "Java_com_b_B_runB", "record")]


@pytest.mark.parametrize("big_endian", [False, True])
def test_a_record_count_ends_its_class(big_endian):
    """``{className, methods, count}``: the count (a jint, then zero padding on 64-bit) bounds the class."""
    image, table = _two_tables(lambda where, table: [where["com/a/A"], table, 1 << 32 if big_endian else 1],
                               big_endian=big_endian)
    tables = find_tables(image, None).tables
    records = [RegistrationRecord(0x9000, "com/a/A", table)]
    assert [(name, cls) for name, cls, _jni, _origin in _classes(image, tables, records)] == [
        ("initA", "com/a/A"), ("runA", None), ("initB", None), ("runB", None)]


@pytest.mark.parametrize("third", [5, 0, -1, (7 << 32) | 1])
def test_a_slot_that_is_no_usable_count_leaves_the_class_to_the_end_of_the_run(third):
    """A count past the run, zero, negative, or with non-zero padding is not a count."""
    image, table = _two_tables(lambda where, table: [where["com/a/A"], table, third & ((1 << 64) - 1)])
    tables = find_tables(image, None).tables
    records = [RegistrationRecord(0x9000, "com/a/A", table)]
    assert {cls for _name, cls, _jni, _origin in _classes(image, tables, records)} == {"com/a/A"}


def test_a_relocated_slot_after_a_record_is_a_pointer_not_a_count():
    image, table = _two_tables(lambda where, table: [where["com/a/A"], table, 0])
    tables = find_tables(image, None).tables
    records = [RegistrationRecord(0x9000, "com/a/A", table)]
    overlaid = image.with_overlay(RelocOverlay([(0x9010, 1)], ptrsize=8))
    assert {cls for _name, cls, _jni, _origin in _classes(overlaid, tables, records)} == {"com/a/A"}
    unreadable = [RegistrationRecord(0x9008, "com/a/A", table)]  # the slot after it is past the region
    assert {cls for _name, cls, _jni, _origin in _classes(image, tables, unreadable)} == {"com/a/A"}


def test_a_record_inside_a_run_leaves_the_entries_before_it_unknown():
    image, table = _two_tables(lambda where, table: [where["com/b/B"], table + 48])
    tables = find_tables(image, None).tables
    records = [RegistrationRecord(0x9000, "com/b/B", table + 48)]
    assert [(name, cls, origin) for name, cls, _jni, origin in _classes(image, tables, records)] == [
        ("initA", None, "scan"), ("runA", None, "scan"), ("initB", "com/b/B", "record"), ("runB", "com/b/B", "record")]


# --------------------------------------------------------------------------- many exports against a large table


def test_distinct_long_name_exports_against_a_large_same_named_table():
    """Each export is one lookup, not a pass over every registered method of the same name."""
    import time

    count = 5000
    image, table, where = table_image([("m", "(I)V", 0x10)] * count, extra_strings=["a/B"])
    tables = find_tables(image, None).tables
    record = RegistrationRecord(0x9000, "a/B", table)
    args = ["".join("IJ"[(n >> bit) & 1] for bit in range(17)) + "Z" for n in range(3000)]
    exports = [ExportName(f"Java_a_B_m__{n}", 0x7000 + 4 * n, "a/B", "m", text) for n, text in enumerate(args)]
    exports += [ExportName("Java_a_B_m__I", 0x6000, "a/B", "m", "I"), ExportName("Java_a_B_m", 0x6100, "a/B", "m"),
                ExportName("Java_a_B_m__I", CODE + 0x10, "a/B", "m", "I")]
    start = time.process_time()
    nmap = bind.build_map(image, tables, records=[record], exports=exports)
    if PERF:
        assert time.process_time() - start < LOOSE_SECONDS
    exported = {m.function: m for m in nmap.methods if m.origin == "export"}
    assert len(exported) == len(args) + 2  # the export at the registered function is the same method
    long_one = exported[0x7000 + 4 * 5]
    assert long_one.signature is None and long_one.prototype.params[2:] == tuple(
        ("jlong" if c == "J" else "jint" if c == "I" else "jboolean", f"arg{i}")
        for i, c in enumerate(args[5], 1))
    conflicts = dict(nmap.conflicts)
    assert set(conflicts) == {0x6000, 0x6100}
    tail = f"(and {count - bind.CONFLICT_EXAMPLES} more)"
    assert conflicts[0x6000][0].startswith("Java_a_B_m__I is exported at 0x6000, but a/B.m(I)V is registered to ")
    assert conflicts[0x6000][0].endswith(tail) and conflicts[0x6100][0].endswith(tail)
    assert sum(1 for m in nmap.methods if m.origin == "record") == count


def test_long_names_match_only_the_methods_with_their_exact_parameters():
    image, table, where = table_image([("m", "(I)V", 0x10), ("m", "!(II)V", 0x20), ("m", "(La)b;)V", 0x30)],
                                      extra_strings=["a/B"])
    tables = find_tables(image, None).tables
    record = RegistrationRecord(0x9000, "a/B", table)
    exports = [ExportName("Java_a_B_m__II", 0x7000, "a/B", "m", "II"),
               ExportName("Java_a_B_m__La_0029b_2", 0x7100, "a/B", "m", "La)b;"),
               ExportName("Java_a_B_m__J", 0x7200, "a/B", "m", "J")]
    nmap = bind.build_map(image, tables, records=[record], exports=exports)
    exported = {m.function: m for m in nmap.methods if m.origin == "export"}
    assert exported[0x7000].signature == "!(II)V" and exported[0x7100].signature == "(La)b;)V"
    assert exported[0x7200].signature is None
    assert [text for _f, (text,) in nmap.conflicts] == [
        f"Java_a_B_m__II is exported at 0x7000, but a/B.m!(II)V is registered to {CODE + 0x20:#x}",
        f"Java_a_B_m__La_0029b_2 is exported at 0x7100, but a/B.m(La)b;)V is registered to {CODE + 0x30:#x}"]


def test_build_map_polls_cancellation_over_exports_and_functions():
    from jni_natives.core.errors import AnalysisCancelled

    image, table, where = table_image([("m", "(I)V", 0x10 + 4 * (i % 500)) for i in range(3000)],
                                      extra_strings=["a/B"])
    tables = find_tables(image, None).tables
    exports = [ExportName(f"Java_a_B_m{i}", 0x7000 + 4 * i, "a/B", f"m{i}") for i in range(3000)]
    with pytest.raises(AnalysisCancelled):  # no registration call: only the export and function loops poll
        bind.build_map(image, tables, exports=exports, should_cancel=lambda: True)
    with pytest.raises(AnalysisCancelled):  # no export either: the function loop
        bind.build_map(image, tables, should_cancel=lambda: True)
    polls = []
    bind.build_map(image, tables, exports=exports, should_cancel=lambda: polls.append(1) and False)
    assert len(polls) >= 3000 // bind.CANCEL_EXPORTS + 3500 // bind.CANCEL_FUNCTIONS


def test_a_map_cut_short_by_a_limit_is_marked_truncated(setup, monkeypatch):
    image, table, where, tables = setup
    calls = [_call(UnknownArg("x"), ConstArg(table), ConstArg(3), site=i) for i in range(5)]
    assert not bind.build_map(image, tables, calls).truncated
    assert bind.build_map(image, tables, calls, truncated=True).truncated
    monkeypatch.setattr(bind, "MAX_REGISTERED_ENTRIES", 7)
    assert bind.build_map(image, tables, calls).truncated
