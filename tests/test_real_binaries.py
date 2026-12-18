"""Opt-in: run the core over real libraries (``JNI_NATIVES_SAMPLES=<directory>``; skipped by default).

Every ELF file below the directory is mapped, its packed relocations are
read and its data is searched; the run must finish without an unexpected
exception and within generous CPU-time limits (:func:`time.process_time`,
which catch algorithmic regressions, not slow or busy machines).
"""

from __future__ import annotations

import os
import time

import pytest

from jni_natives.core import bind, elf, relocs, scan
from jni_natives.core.errors import ParseError

SAMPLES = os.environ.get("JNI_NATIVES_SAMPLES", "")
pytestmark = pytest.mark.skipif(not SAMPLES or not os.path.isdir(SAMPLES),
                                reason="set JNI_NATIVES_SAMPLES to a directory of libraries")
MAX_FILE = 256 << 20


def _files():
    if not SAMPLES or not os.path.isdir(SAMPLES):
        return []
    found = []
    for directory, _subdirectories, names in os.walk(SAMPLES):
        for name in sorted(names):
            path = os.path.join(directory, name)
            try:
                with open(path, "rb") as handle:
                    if handle.read(4) == b"\x7fELF" and os.path.getsize(path) <= MAX_FILE:
                        found.append(path)
            except OSError:
                continue
    return found


@pytest.mark.parametrize("path", _files() or ["(none)"])
def test_real_library(path):
    if path == "(none)":
        pytest.skip("no ELF files in the sample directory")
    with open(path, "rb") as handle:
        data = handle.read()
    read = lambda offset, size: data[offset:offset + size]  # noqa: E731
    start = time.process_time()
    try:
        info = elf.parse_elf(read, len(data))
        image = elf.map_image(info, read)
        overlay, summary = relocs.overlay_for_elf(info, read, image, 0, plain=True)
    except ParseError as exc:
        pytest.skip(f"not a library the core maps: {exc}")
    image = image.with_overlay(overlay)
    result = scan.find_tables(image, None)
    records = scan.find_registration_records(image, None, [e.address for t in result.tables for e in t.entries])
    nmap = bind.build_map(image, result.tables, records=records, ptrsize=image.ptrsize)
    elapsed = time.process_time() - start
    if os.environ.get("JNI_NATIVES_PERF"):
        assert elapsed < 60 + len(data) / (1 << 20), elapsed  # CPU-time algorithmic-regression guard, not a benchmark
    assert len(nmap.methods) == sum(len(t.entries) for t in nmap.tables)
    assert all(s.kind for s in summary.sources)
