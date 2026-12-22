"""Comments and reports.

Comment lines the plugin writes start with :data:`COMMENT_PREFIX`; merging
replaces only those lines, so a re-run leaves the user's own comment text
alone and produces the same comment.  Reports are Markdown (with every
value from the binary in an escaped code span) and plain text, with at
most :data:`MAX_ROWS` rows per table.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .model import NativeMap, NativeMethod, Registration, RelocSummary, Unresolved

__all__ = ["COMMENT_PREFIX", "MAX_COMMENT_LINES", "MAX_ROWS", "entry_comment", "function_comment", "markdown",
           "merge_comment", "plaintext", "site_comment", "strip_comment", "summary_rows", "unresolved_comment"]

COMMENT_PREFIX = "[jni-natives]"
MAX_ROWS = 20000
MAX_COMMENT_LINES = 16
#: Longest value shown in one report cell or comment line.
MAX_CELL = 300


def _clip(text: str, limit: int = MAX_CELL) -> str:
    text = "".join(char if char.isprintable() else f"\\x{ord(char):02x}" for char in str(text))
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _java(method: NativeMethod) -> str:
    owner = method.class_name if method.class_name is not None else "<unknown class>"
    return f"{owner}.{method.method}{method.signature or ''}"


# --------------------------------------------------------------------------- comments


def entry_comment(method: NativeMethod) -> List[str]:
    """The comment for a table entry: the Java method it registers and the function."""
    target = method.jni_name if method.jni_name else f"{method.function:#x}"
    return [f"{COMMENT_PREFIX} {_clip(_java(method))} -> {_clip(target)}"]


def function_comment(methods: Sequence[NativeMethod]) -> List[str]:
    """The comment for a native function: every Java method bound to it (``shared`` when several)."""
    lines: List[str] = []
    ordered = sorted(methods, key=lambda m: (m.class_name or "", m.method, m.signature or ""))
    shared = len(ordered) > 1
    for method in ordered[:MAX_COMMENT_LINES]:
        how = {"call": "registered", "scan": "in a method table", "record": "in a method table",
               "export": "exported"}.get(method.origin, method.origin)
        lines.append(f"{COMMENT_PREFIX} native {_clip(_java(method))} ({how}"
                     f"{', shared' if shared else ''}{', fast native' if method.fast else ''})")
    if len(ordered) > MAX_COMMENT_LINES:
        lines.append(f"{COMMENT_PREFIX} ... and {len(ordered) - MAX_COMMENT_LINES} more")
    return lines


def site_comment(registrations: Sequence[Registration]) -> List[str]:
    """The comment for a registration call."""
    lines = []
    for reg in registrations[:MAX_COMMENT_LINES]:
        owner = reg.class_name if reg.class_name is not None else f"<unknown class: {reg.class_source}>"
        via = "" if not reg.chain else f" (through the call at {reg.chain[-1]:#x})"
        lines.append(f"{COMMENT_PREFIX} {_clip(reg.via_kind)}: {_clip(owner)}, {reg.count} methods from the table at "
                     f"{reg.table:#x}{via}")
    if len(registrations) > MAX_COMMENT_LINES:
        lines.append(f"{COMMENT_PREFIX} ... and {len(registrations) - MAX_COMMENT_LINES} more")
    return lines


def unresolved_comment(item: Unresolved) -> List[str]:
    return [f"{COMMENT_PREFIX} registration not resolved: {_clip(item.reason)}"]


def strip_comment(text: str) -> str:
    """``text`` without the plugin's lines."""
    if not text:
        return ""
    return "\n".join(line for line in text.split("\n") if not line.startswith(COMMENT_PREFIX)).strip("\n")


def merge_comment(existing: str, lines: Iterable[str]) -> str:
    """The user's comment text followed by the plugin's current ``lines`` (idempotent)."""
    kept = strip_comment(existing or "")
    new = "\n".join(line for line in lines if line)
    if kept and new:
        return f"{kept}\n{new}"
    return kept or new


# --------------------------------------------------------------------------- reports


def _code(text: object) -> str:
    """``text`` as a Markdown code span that is safe inside a table cell."""
    value = _clip(str(text)).replace("|", "\\|")
    if not value:
        return ""
    fence = "``" if "`" in value else "`"
    pad = " " if fence == "``" or value.startswith("`") or value.endswith("`") else ""
    return f"{fence}{pad}{value}{pad}{fence}"


def _text(text: object) -> str:
    """``text`` as plain Markdown table text: clipped, ``|`` escaped and no HTML (``<``, ``>``, ``&`` escaped)."""
    value = _clip(str(text)).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return value.replace("|", "\\|")


def _hex(value: Optional[int]) -> str:
    return f"{value:#x}" if isinstance(value, int) else ""


def summary_rows(nmap: NativeMap) -> List[Tuple[str, str]]:
    methods = nmap.methods
    functions = {m.function for m in methods}
    shared = {m.function for m in methods if m.shared}
    rows = [
        ("Native methods", len(methods)),
        ("With a known class", sum(1 for m in methods if m.class_name is not None)),
        ("Functions", len(functions)),
        ("Shared functions", len(shared)),
        ("External targets", len({m.function for m in methods if m.external})),
        ("Method tables", len(nmap.tables)),
        ("Resolved registrations", len(nmap.registrations)),
        ("Unresolved registrations", len(nmap.unresolved)),
        ("Java_ exports", len(nmap.exports)),
        ("Conflicts", len(nmap.conflicts)),
    ]
    # a limit that cut the search short makes these counts lower bounds
    bounded = ("Native methods", "Method tables", "Resolved registrations") if nmap.truncated else ()
    return [(label, f"at least {value}" if label in bounded else str(value)) for label, value in rows]


def _method_rows(nmap: NativeMap) -> List[Tuple[str, ...]]:
    rows = []
    for m in nmap.methods:
        flags = []
        if m.shared:
            flags.append("shared")
        if m.external:
            flags.append("external")
        if m.fast:
            flags.append("fast")
        if m.thumb:
            flags.append("thumb")
        rows.append((m.class_name or "?", m.method, m.signature or "", _hex(m.function), m.jni_name or "",
                     m.origin + (f" ({', '.join(flags)})" if flags else ""), m.class_source))
    return rows


def _registration_rows(nmap: NativeMap) -> List[Tuple[str, ...]]:
    return [(_hex(r.site), _hex(r.function), r.via_kind, r.class_name or "?", r.class_source, _hex(r.table),
             str(r.count), " <- ".join(_hex(c) for c in r.chain), r.note) for r in nmap.registrations]


def _unresolved_rows(nmap: NativeMap) -> List[Tuple[str, ...]]:
    return [(_hex(u.site), _hex(u.function), u.reason, " <- ".join(_hex(c) for c in u.chain))
            for u in nmap.unresolved]


def _conflict_rows(nmap: NativeMap) -> List[Tuple[str, ...]]:
    return [(_hex(function), "; ".join(texts)) for function, texts in nmap.conflicts]


def _table_rows(nmap: NativeMap) -> List[Tuple[str, ...]]:
    return [(_hex(t.address), str(len(t.entries)), t.origin) for t in nmap.tables]


def _reloc_rows(relocs: Optional[RelocSummary]) -> List[Tuple[str, ...]]:
    if relocs is None:
        return []
    return [(s.kind, str(s.count), "yes" if s.applied_by_view else "no", str(s.overlaid), str(s.skipped), s.note)
            for s in relocs.sources]


def _sections(nmap: NativeMap, relocs: Optional[RelocSummary], applied: Sequence[Tuple[str, str]]
              ) -> List[Tuple[str, Tuple[str, ...], List[Tuple[str, ...]], Tuple[int, ...]]]:
    """``(heading, columns, rows, code columns)`` of every report table."""
    return [
        ("Native methods", ("Class", "Method", "Signature", "Function", "JNI name", "Origin", "Class source"),
         _method_rows(nmap), (0, 1, 2, 4)),
        ("Registrations", ("Call", "In function", "Via", "Class", "Class source", "Table", "Entries", "Callers",
                           "Note"), _registration_rows(nmap), (3,)),
        ("Unresolved registrations", ("Call", "In function", "Reason", "Callers"), _unresolved_rows(nmap), ()),
        ("Shared or conflicting functions", ("Function", "Methods"), _conflict_rows(nmap), (1,)),
        ("Method tables", ("Address", "Entries", "Origin"), _table_rows(nmap), ()),
        ("Relocations", ("Source", "Relocations", "Applied by the view", "Overlaid", "Skipped", "Note"),
         _reloc_rows(relocs), ()),
        ("Changes", ("Change", "Count"), [tuple(row) for row in applied], ()),
    ]


def markdown(nmap: NativeMap, relocs: Optional[RelocSummary] = None, applied: Sequence[Tuple[str, str]] = (),
             title: str = "JNI Native Map") -> str:
    lines = [f"# {_text(title)}", ""]
    lines += ["| Item | Count |", "|---|---|"]
    lines += [f"| {label} | {value} |" for label, value in summary_rows(nmap)]
    if relocs is not None and relocs.delta:
        lines += ["", f"The view is rebased by {relocs.delta:#x} from the link address."]
    for heading, columns, rows, code in _sections(nmap, relocs, applied):
        if not rows:
            continue
        lines += ["", f"## {heading}", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for row in rows[:MAX_ROWS]:
            cells = [_code(cell) if index in code else _text(cell) for index, cell in enumerate(row)]
            lines.append("| " + " | ".join(cells) + " |")
        if len(rows) > MAX_ROWS:
            lines += ["", f"Only the first {MAX_ROWS} of {len(rows)} rows are shown."]
    notes = list(nmap.notes) + (list(relocs.notes) if relocs is not None else [])
    if notes:
        lines += ["", "## Notes", ""] + [f"- {_text(note)}" for note in notes[:MAX_ROWS]]
    if not nmap.methods:
        lines += ["", "No JNI native methods were found."]
    return "\n".join(lines) + "\n"


def plaintext(nmap: NativeMap, relocs: Optional[RelocSummary] = None, applied: Sequence[Tuple[str, str]] = (),
              title: str = "JNI Native Map") -> str:
    lines = [_clip(title), "=" * min(len(_clip(title)), 80), ""]
    width = max(len(label) for label, _value in summary_rows(nmap))
    lines += [f"{label.ljust(width)}  {value}" for label, value in summary_rows(nmap)]
    if relocs is not None and relocs.delta:
        lines += ["", f"The view is rebased by {relocs.delta:#x} from the link address."]
    for heading, columns, rows, _code_columns in _sections(nmap, relocs, applied):
        if not rows:
            continue
        lines += ["", heading, "-" * len(heading), "  ".join(columns)]
        for row in rows[:MAX_ROWS]:
            lines.append("  ".join(_clip(cell) for cell in row))
        if len(rows) > MAX_ROWS:
            lines.append(f"Only the first {MAX_ROWS} of {len(rows)} rows are shown.")
    notes = list(nmap.notes) + (list(relocs.notes) if relocs is not None else [])
    if notes:
        lines += ["", "Notes", "-----"] + [f"- {_clip(note)}" for note in notes[:MAX_ROWS]]
    if not nmap.methods:
        lines += ["", "No JNI native methods were found."]
    return "\n".join(lines) + "\n"


def methods_by_function(nmap: NativeMap) -> Dict[int, List[NativeMethod]]:
    out: Dict[int, List[NativeMethod]] = {}
    for method in nmap.methods:
        out.setdefault(method.function, []).append(method)
    return out
