from __future__ import annotations

import gzip
import os

import binaryninja as bn
import pytest

import elfgen
import jniviews
from jni_natives import bn_adapter as adapter
from jni_natives import plugin

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLASS = "com/example/jni/Native"


@pytest.fixture(autouse=True)
def _registered():
    plugin._RUNNING.clear()
    plugin._register_settings()
    yield
    plugin._RUNNING.clear()


def fixture_view(name="a64_aps2.so", onload=True, **kwargs):
    with open(os.path.join(DATA, name + ".gz"), "rb") as handle:
        raw = gzip.decompress(handle.read())
    view = jniviews.view_from_elf(raw, **kwargs)
    if onload:
        class_at = raw.index(CLASS.encode())
        table = {"a64_aps2.so": 0x84A8, "x64_aps2.so": 0x8490}[name]
        start = max(s.end for s in view.segments if s.executable) - 0x40
        jniviews.onload_registration(view, start, class_at, table, 3)
        jniviews.define_symbols(view, [(bn.SymbolType.FunctionSymbol, start, "JNI_OnLoad")])
    return view


# --------------------------------------------------------------------------- options


def test_options_defaults_and_settings():
    options = plugin.Options.from_settings()
    assert options == plugin.Options() and options.max_scan_mib == 512
    settings = bn.Settings()
    settings.set_bool("jni_natives.nameFunctions", False)
    settings.set_integer("jni_natives.maxScanMiB", 99999)
    options = plugin.Options.from_settings()
    assert not options.name_functions and options.max_scan_mib == 4096
    settings.set_integer("jni_natives.maxScanMiB", "lots")  # type: ignore[arg-type]
    assert plugin.Options.from_settings().max_scan_mib == 512
    assert options.apply_options() == adapter.ApplyOptions(False, True, True, True)


def test_options_without_registered_settings_or_with_a_broken_api(monkeypatch):
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()

    class Broken(bn.Settings):
        def contains(self, key):
            raise RuntimeError("settings unavailable")

    monkeypatch.setattr(bn, "Settings", Broken)
    assert plugin.Options.from_settings() == plugin.Options()


def test_settings_that_cannot_be_registered_are_reported():
    bn.Settings.reset()
    bn.Settings.fail_register = True
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_settings_schema():
    keys = {name for name, _props in plugin.SETTINGS}
    assert keys == {"nameFunctions", "typeFunctions", "typeTables", "tagFunctions", "showReport", "maxScanMiB"}
    titles = {name: props["title"] for name, props in plugin.SETTINGS}
    assert titles["maxScanMiB"] == "Data scan limit (MiB)" and titles["nameFunctions"] == "Name native functions"
    scan = dict(plugin.SETTINGS)["maxScanMiB"]
    assert (scan["default"], scan["minValue"], scan["maxValue"]) == (512, 1, 4096)


# --------------------------------------------------------------------------- tasks


def test_map_native_methods_applies_and_reports():
    view = fixture_view()
    task = plugin.map_native_methods(view)
    assert task.completed and not task.cancelled_run
    assert view.get_symbol_at(0x4484).name == "Java_com_example_jni_Native_add"
    assert view.get_function_at(0x4498).user_type.text.startswith("jlong")
    (_view, title, markdown, text) = bn.REPORTS[-1]
    assert title == "JNI Native Map: libnative.so" and "| Native methods | 3 |" in markdown
    assert "## Changes" in markdown and "APS2 RELA" in markdown and "Native methods" in text
    assert any("3 native methods (3 with a class)" in t for _l, t, _g in bn.LOG)
    assert task.relocs.sources[0].overlaid == 9 and len(task.nmap.methods) == 3


def test_show_report_changes_nothing():
    view = fixture_view()
    task = plugin.show_report_command(view)
    assert task.completed and view.mutations == [] and "## Changes" not in bn.REPORTS[-1][2]
    assert "Java_com_example_jni_Native_add" in bn.REPORTS[-1][2]


def test_without_the_report_setting_nothing_found_is_a_message():
    bn.Settings().set_bool("jni_natives.showReport", False)
    view = bn.BinaryView(b"\0" * 0x100, view_type="Mapped")
    bn.STATE["ui"] = True
    task = plugin.map_native_methods(view)
    assert task.completed and bn.REPORTS == []
    assert bn.MESSAGES and "No JNI native methods were found" in bn.MESSAGES[-1][1]
    found = fixture_view()
    plugin.map_native_methods(found)
    assert bn.REPORTS == [] and found.get_symbol_at(0x4484) is not None


def test_jlong_note_and_stdcall_on_windows_x86():
    view = fixture_view(onload=False)
    view.define_user_type("jlong", bn.Type("typedef", 4, "jlong"))
    task = plugin.show_report_command(view)
    assert any("int64_t is used" in note for note in task.nmap.notes)
    mix = next(m for m in task.nmap.methods if m.method == "mix")
    assert mix.prototype.ret == "int64_t"


def test_only_one_task_per_view():
    view = fixture_view()
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.map_native_methods(view) is None
    assert plugin.show_report_command(view) is None and plugin.map_table_here(view, 0x84A8) is None
    assert any("already running" in t for level, t, _g in bn.LOG if level == "warn")
    assert bn.TASKS == []  # no task was even built, so none is left in the status bar
    plugin._RUNNING.clear()
    assert plugin.map_native_methods(view) is not None and plugin._RUNNING == set()
    assert len(bn.TASKS) == 1 and all(task.finished for task in bn.TASKS)


def test_views_without_a_session_use_their_identity():
    class Anonymous:
        file = None

    view = Anonymous()
    assert plugin._view_key(view) == ("object", id(view))
    assert plugin._file_name(view) == "view"


def test_a_failing_start_releases_the_guard(monkeypatch):
    view = fixture_view()

    def boom(self):
        raise RuntimeError("thread refused")

    monkeypatch.setattr(plugin.MapTask, "start", boom)
    with pytest.raises(RuntimeError):
        plugin._launch(view, lambda: plugin.MapTask(view))
    assert plugin._RUNNING == set()
    assert len(bn.TASKS) == 1 and all(task.finished for task in bn.TASKS)  # finished although it never ran
    with pytest.raises(RuntimeError):
        plugin.map_native_methods(view)
    assert plugin._RUNNING == set() and len(bn.TASKS) == 2 and all(task.finished for task in bn.TASKS)

    def no_task():
        raise ValueError("cannot build")

    with pytest.raises(ValueError):
        plugin._launch(view, no_task)
    assert plugin._RUNNING == set()


def test_every_task_finishes():
    view = fixture_view()
    plugin.map_native_methods(view)
    plugin.show_report_command(view)
    plugin.map_table_here(view, 0x84A8)
    plugin.map_table_here(view, 0x84A8 + 8)  # no table there
    assert len(bn.TASKS) == 4 and all(task.finished for task in bn.TASKS)


def test_a_failing_settings_registration_keeps_the_commands(monkeypatch):
    def broken():
        raise RuntimeError("settings store unavailable")

    monkeypatch.setattr(plugin, "_register_settings", broken)
    plugin._REGISTERED = False
    try:
        plugin.register()
        assert len(bn.PluginCommand.registered) == 3
        assert any("could not be registered" in t and "defaults are used" in t for _l, t, _g in bn.LOG)
    finally:
        plugin._REGISTERED = True


def test_cancellation_reverts_and_is_logged():
    view = fixture_view()
    bn.BackgroundTaskThread.cancel_after = 6
    task = plugin.map_native_methods(view)
    assert task.cancelled_run and not task.completed
    assert view.get_symbol_at(0x4484) is None and view.comments == {}
    assert any("cancelled" in t for level, t, _g in bn.LOG if level == "warn")


def test_cancelling_while_applying(monkeypatch):
    view = fixture_view()
    real = adapter.apply_map

    def cancelled_apply(bv, nmap, options, progress=None, cancelled=None):
        return real(bv, nmap, options, progress=progress, cancelled=lambda: True)

    monkeypatch.setattr(adapter, "apply_map", cancelled_apply)
    task = plugin.map_native_methods(view)
    assert task.cancelled_run and view.get_symbol_at(0x4484) is None and bn.REPORTS == []


def test_failures_are_logged_and_shown(monkeypatch):
    view = fixture_view()
    bn.STATE["ui"] = True

    def broken(*args, **kwargs):
        raise RuntimeError("scanner broke")

    monkeypatch.setattr(plugin, "find_tables", broken)
    task = plugin.map_native_methods(view)
    assert not task.completed
    assert any("MapTask failed" in t and "scanner broke" in t for level, t, _g in bn.LOG if level == "error")
    assert bn.MESSAGES[-1][1] == "The command failed; the details are in the log."


def test_map_table_here():
    view = fixture_view()
    task = plugin.map_table_here(view, 0x84A8)
    assert task.completed and len(task.nmap.methods) == 3
    assert view.get_data_var_at(0x84A8) is not None
    assert bn.REPORTS[-1][1] == "JNI Native Map: table at 0x84a8 in libnative.so"
    # the call that references the table is read, so the class is known
    view.add_code_ref(0x4500, 0x84A8, max(s.end for s in view.segments if s.executable) - 0x40)
    task = plugin.map_table_here(view, 0x84A8)
    assert {m.class_name for m in task.nmap.methods} == {CLASS}


def test_map_table_here_accepts_lenient_names():
    lib = elfgen.make_library(methods=(("a.b<c>", "(I)V"), ("ok", "()V")), packing="relr")
    view = jniviews.view_from_elf(lib.data)
    report = plugin.show_report_command(view)
    assert [m.method for m in report.nmap.methods] == ["ok"]
    task = plugin.map_table_here(view, lib.table)
    assert [m.method for m in task.nmap.methods] == ["a.b<c>", "ok"]


def test_map_table_here_without_a_table():
    view = fixture_view()
    task = plugin.map_table_here(view, 0x84A8 + 8)
    assert not task.completed
    assert any("No JNINativeMethod table at 0x84b0" in t for level, t, _g in bn.LOG if level == "warn")
    with pytest.raises(ValueError):
        plugin.map_table_here(None, 5)


# --------------------------------------------------------------------------- command wrappers


def test_safe_wrappers():
    def explode(bv):
        raise RuntimeError("boom")

    bn.STATE["ui"] = True
    assert plugin._safe(explode)(None) is None
    assert any("explode failed: boom" in t for level, t, _g in bn.LOG if level == "error")
    assert bn.MESSAGES[-1][1] == "boom"

    def bad_check(bv):
        raise RuntimeError("no")

    assert plugin._safe_check(bad_check)(None) is False
    assert plugin._has_view(object()) and not plugin._has_view(None)
    assert plugin._has_address(object(), 4) and not plugin._has_address(object(), "4")


def test_register_is_idempotent():
    plugin._REGISTERED = False
    try:
        plugin.register()
        count = len(bn.PluginCommand.registered)
        plugin.register()
        assert count == len(bn.PluginCommand.registered) == 3
        assert [c["kind"] for c in bn.PluginCommand.registered] == ["view", "view", "address"]
    finally:
        plugin._REGISTERED = True


def test_records_are_searched_for_every_table_entry(monkeypatch):
    """A scanned run can hold several tables back to back, so a [class name][table] record may point at any entry
    of it, not only at the run's first."""
    view = fixture_view()
    targets = []
    real = plugin.find_registration_records

    def recording(image, ranges, table_starts, **kwargs):
        targets.append(list(table_starts))
        return real(image, ranges, table_starts, **kwargs)

    monkeypatch.setattr(plugin, "find_registration_records", recording)
    task = plugin.show_report_command(view)
    assert task.completed and targets == [[0x84A8, 0x84A8 + 24, 0x84A8 + 48]]


def test_both_tasks_read_symbols_with_cancellation_and_progress(monkeypatch):
    view = fixture_view()
    seen = []
    real = adapter.view_symbols

    def recording(bv, named_by_plugin=(), **kwargs):
        seen.append(kwargs)
        return real(bv, named_by_plugin, **kwargs)

    monkeypatch.setattr(adapter, "view_symbols", recording)
    assert plugin.show_report_command(view).completed and plugin.map_table_here(view, 0x84A8).completed
    assert len(seen) == 2 and all(callable(k.get("cancelled")) and callable(k.get("progress")) for k in seen)


def test_map_table_here_follows_a_registration_helper_and_keeps_to_its_table():
    """``registerNativeMethods(env, "cls", gMethods, NELEM(gMethods))`` through an unnamed static helper."""
    view = fixture_view(onload=False)
    with open(os.path.join(DATA, "a64_aps2.so.gz"), "rb") as handle:
        class_at = gzip.decompress(handle.read()).index(CLASS.encode())
    end = max(s.end for s in view.segments if s.executable)
    helper_at, caller_at, other_at = end - 0x40, end - 0x80, end - 0xC0
    helper = jniviews.IL(view, helper_at, ("env", "name", "methods", "count"))
    helper.call(helper.env_fn("env", 6), [helper.use("env", 0), helper.use("name", 0)], output="cls")
    helper.call(helper.env_fn("env", 215), [helper.use("env", 0), helper.use("cls"), helper.use("methods", 0),
                                            helper.use("count", 0)])
    for start, table in ((caller_at, 0x84A8), (other_at, 0x9000)):
        caller = jniviews.IL(view, start, ("env",))
        site = caller.call(caller.const_ptr(helper_at), [caller.use("env", 0), caller.const_ptr(class_at),
                                                          caller.const_ptr(table), caller.const(3)])
        view.add_code_ref(site, helper_at, start)
        caller.func.callees = [helper_at]
    view.add_code_ref(caller_at + 0x10, 0x84A8, caller_at)  # only this caller references the table
    task = plugin.map_table_here(view, 0x84A8)
    assert task.completed and {m.class_name for m in task.nmap.methods} == {CLASS}
    assert [(r.table, r.class_name) for r in task.nmap.registrations] == [(0x84A8, CLASS)]
    assert task.nmap.unresolved == () and [t.address for t in task.nmap.tables] == [0x84A8]
    assert view.get_symbol_at(0x4484).name == "Java_com_example_jni_Native_add"


# --------------------------------------------------------------------------- limits in the report


def test_map_table_here_says_when_it_reached_its_entry_limit(monkeypatch):
    view = fixture_view()
    monkeypatch.setattr(plugin, "TABLE_HERE_ENTRIES", 2)
    task = plugin.map_table_here(view, 0x84A8)
    assert task.completed and len(task.nmap.tables[0].entries) == 2 and task.nmap.truncated
    text = "the table at 0x84a8 has at least 2 valid entries; read up to the 2-entry limit"
    assert text in task.nmap.notes and any(t == text for level, t, _g in bn.LOG if level == "warn")
    markdown = bn.REPORTS[-1][2]
    assert "| Native methods | at least 2 |" in markdown and "| Method tables | at least 1 |" in markdown
    monkeypatch.setattr(plugin, "TABLE_HERE_ENTRIES", 4096)
    task = plugin.map_table_here(view, 0x84A8)
    assert not task.nmap.truncated and "| Native methods | 3 |" in bn.REPORTS[-1][2]


def test_limits_reached_while_reading_reach_the_report(monkeypatch):
    view = fixture_view()
    monkeypatch.setattr(adapter, "MAX_IMAGE_BYTES", 0x200)  # the first segment is larger
    task = plugin.show_report_command(view)
    assert task.completed and task.nmap.truncated
    assert any("segments past it were not read" in note for note in task.nmap.notes)
    assert "at least" in bn.REPORTS[-1][2]
    assert any("at least" in t for level, t, _g in bn.LOG if level == "info")


def test_adapter_limit_notes_reach_the_map(monkeypatch):
    view = fixture_view()
    monkeypatch.setattr(adapter, "MAX_IL_INSTRUCTIONS", 0)
    task = plugin.show_report_command(view)
    assert task.completed and task.nmap.truncated
    assert any("instructions each" in note for note in task.nmap.notes)


def test_map_table_here_polls_cancellation_over_references(monkeypatch):
    view = fixture_view()
    for index in range(3000):
        view.add_code_ref(0x4500 + index, 0x84A8, None)
    polls = []
    real = plugin.TableHereTask._check

    def counting(self):
        polls.append(1)
        return real(self)

    monkeypatch.setattr(plugin.TableHereTask, "_check", counting)
    task = plugin.map_table_here(view, 0x84A8)
    assert task.completed and len(polls) == 3


def test_scan_limit_setting_names_the_view_read_limit():
    scan = dict(plugin.SETTINGS)["maxScanMiB"]
    assert "512 MiB" in scan["description"] and "four times the file size plus 1 MiB" in scan["description"]
