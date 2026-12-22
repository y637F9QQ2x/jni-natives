from __future__ import annotations

import re

from jni_natives.core import report
from jni_natives.core.model import (MethodDescriptor, MethodEntry, MethodTable, NativeMap, NativeMethod, Prototype,
                                    Registration, RelocSource, RelocSummary, Unresolved)

PROTO = Prototype("jint", (("JNIEnv*", "env"), ("jobject", "obj"), ("jint", "arg1")))


def _method(name="add", cls="a/B", function=0x1000, origin="call", **kwargs):
    values = dict(signature="(I)I", thumb=False, entry=0x3000, site=0x500, jni_name=f"Java_a_B_{name}",
                  prototype=PROTO)
    values.update(kwargs)
    return NativeMethod(cls, name, values["signature"], function, values["thumb"], origin, values["entry"],
                        values["site"], values["jni_name"], values["prototype"], values.get("shared", False),
                        values.get("class_source", "FindClass(string at 0x10)"), values.get("external", False),
                        values.get("fast", False))


def _map(**kwargs):
    entry = MethodEntry(0x3000, "add", "(I)I", MethodDescriptor(("I",), "I"), 0x1000, False, 0x10, 0x20)
    values = dict(methods=(_method(),), tables=(MethodTable(0x3000, (entry,)),),
                  registrations=(Registration(0x500, 0x400, "RegisterNatives (JNIEnv slot 215)", "a/B",
                                              "FindClass(string at 0x10)", 0x3000, 1),),
                  unresolved=(Unresolved(0x600, 0x400, "table unknown (computed)", (0x700,)),),
                  conflicts=((0x2000, ("a/B.x()V", "a/B.y()J")),), notes=("a note",))
    values.update(kwargs)
    return NativeMap(**values)


def test_comments_are_prefixed_and_describe_the_method():
    assert report.entry_comment(_method()) == ["[jni-natives] a/B.add(I)I -> Java_a_B_add"]
    unknown = _method(cls=None, jni_name=None)
    assert report.entry_comment(unknown) == ["[jni-natives] <unknown class>.add(I)I -> 0x1000"]
    lines = report.function_comment([_method("b"), _method("a", origin="export", fast=True)])
    assert lines == ["[jni-natives] native a/B.a(I)I (exported, shared, fast native)",
                     "[jni-natives] native a/B.b(I)I (registered, shared)"]
    assert report.function_comment([_method(origin="scan")]) == ["[jni-natives] native a/B.add(I)I (in a method table)"]
    many = report.function_comment([_method(f"m{i:02}") for i in range(20)])
    assert len(many) == report.MAX_COMMENT_LINES + 1 and many[-1] == "[jni-natives] ... and 4 more"


def test_site_comments():
    regs = [Registration(0x500, 0x400, "jniRegisterNativeMethods", None, "decrypted", 0x3000, 2, (0x700,))]
    assert report.site_comment(regs) == [
        "[jni-natives] jniRegisterNativeMethods: <unknown class: decrypted>, 2 methods from the table at 0x3000 "
        "(through the call at 0x700)"]
    many = report.site_comment(regs * 20)
    assert len(many) == 17 and many[-1].endswith("and 4 more")
    assert report.unresolved_comment(Unresolved(1, 2, "why")) == ["[jni-natives] registration not resolved: why"]


def test_merge_and_strip_are_idempotent():
    existing = "my note\n[jni-natives] old line\nmore of mine"
    merged = report.merge_comment(existing, ["[jni-natives] new line"])
    assert merged == "my note\nmore of mine\n[jni-natives] new line"
    assert report.merge_comment(merged, ["[jni-natives] new line"]) == merged
    assert report.strip_comment(merged) == "my note\nmore of mine"
    assert report.merge_comment("", ["[jni-natives] x", ""]) == "[jni-natives] x"
    assert report.merge_comment("[jni-natives] gone", []) == "" and report.strip_comment("") == ""
    assert report.merge_comment(None, ["[jni-natives] y"]) == "[jni-natives] y"  # type: ignore[arg-type]


def test_values_from_the_binary_are_escaped_in_markdown():
    weird = _method("a|b`c", cls="p/Q", jni_name="J|x")
    text = report.markdown(_map(methods=(weird,)), title="T")
    assert "`` a\\|b`c ``" in text and "`J\\|x`" in text and "\n## Native methods\n" in text
    assert report._code("") == "" and report._code("`x") == "`` `x ``"
    assert report._clip("a\x01b") == "a\\x01b" and report._clip("x" * 400).endswith("...")


def test_markdown_and_plaintext_sections():
    relocs = RelocSummary((RelocSource("APS2 RELA", 9, False, 9, 0, "overlay used"),), 0x1000, ("reloc note",))
    applied = [("Functions named", "1")]
    md = report.markdown(_map(), relocs, applied, "JNI Native Map: lib.so")
    for heading in ("# JNI Native Map: lib.so", "## Registrations", "## Unresolved registrations",
                    "## Shared or conflicting functions", "## Method tables", "## Relocations", "## Changes",
                    "## Notes", "rebased by 0x1000", "- reloc note", "- a note", "| Native methods | 1 |"):
        assert heading in md, heading
    assert "No JNI native methods were found" not in md
    text = report.plaintext(_map(), relocs, applied, "JNI Native Map: lib.so")
    for needle in ("JNI Native Map: lib.so", "Native methods  ", "Registrations\n-------------", "0x3000  1  scan",
                   "rebased by 0x1000", "Notes\n-----"):
        assert needle in text, needle


def test_empty_map_reports():
    empty = NativeMap()
    assert "No JNI native methods were found." in report.markdown(empty)
    assert "No JNI native methods were found." in report.plaintext(empty)
    assert "## Relocations" not in report.markdown(empty, RelocSummary())


def test_rows_are_capped(monkeypatch):
    monkeypatch.setattr(report, "MAX_ROWS", 3)
    nmap = _map(methods=tuple(_method(f"m{i}") for i in range(5)))
    assert "Only the first 3 of 5 rows are shown." in report.markdown(nmap)
    assert "Only the first 3 of 5 rows are shown." in report.plaintext(nmap)


def test_summary_rows_and_flags():
    methods = (_method("a", shared=True, external=True, fast=True, thumb=True), _method("b", function=0x2000))
    rows = dict(report.summary_rows(_map(methods=methods)))
    assert rows["Native methods"] == "2" and rows["Shared functions"] == "1" and rows["External targets"] == "1"
    assert rows["Functions"] == "2" and rows["Conflicts"] == "1"
    assert "call (shared, external, fast, thumb)" in report.markdown(_map(methods=methods))
    grouped = report.methods_by_function(_map(methods=methods))
    assert sorted(grouped) == [0x1000, 0x2000]


def test_no_value_from_the_binary_reaches_the_markdown_as_html():
    hostile = "<img/src=x/onerror=alert(1)>"
    conflict = ((0x10, (f"{hostile}.m(I)V", "a/B.n()V")),)
    unresolved = (Unresolved(0x600, 0x400, f"reason {hostile} & more"),)
    nmap = _map(conflicts=conflict, unresolved=unresolved, notes=(f"note {hostile}",))
    text = report.markdown(nmap, title=f"JNI Native Map: {hostile}")
    outside_code = re.sub(r"`[^`]*`", "", text)  # code spans are shown literally
    assert "<img" not in outside_code and "&lt;img/src=x/onerror=alert(1)&gt;" in text and "&amp; more" in text
    assert f"| 0x10 | `{hostile}.m(I)V; a/B.n()V` |" in text
    assert hostile in report.plaintext(nmap)  # plain text is shown as text, unescaped


def test_counts_cut_short_by_a_limit_read_at_least():
    rows = dict(report.summary_rows(_map(truncated=True)))
    assert rows["Native methods"] == "at least 1" and rows["Method tables"] == "at least 1"
    assert rows["Resolved registrations"] == "at least 1"
    assert rows["Unresolved registrations"] == "1" and rows["Functions"] == "1"
    assert "| Native methods | at least 1 |" in report.markdown(_map(truncated=True))
    assert "at least 1" in report.plaintext(_map(truncated=True))
    plain = dict(report.summary_rows(_map()))
    assert plain["Native methods"] == "1" and "at least" not in report.markdown(_map())
