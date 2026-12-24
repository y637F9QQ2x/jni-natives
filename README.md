# JNI Native Map

JNI Native Map maps the Java native methods of a JNI library to the
functions that implement them. It is aimed at Android `.so` files. It finds
the `JNINativeMethod` tables in the data sections (also when their pointers exist
only in Android packed or RELR relocations), resolves the `RegisterNatives`
calls that register them and the classes they register them for, adds the
`Java_` exports, and then names, types, comments and tags the functions.
Scanning and call resolution work on any view, so desktop JNI libraries (ELF,
PE, Mach-O) are covered too.

All commands are in the `Plugins > JNI Native Map` menu; the settings are
under `Settings > JNI Native Map` (keys `jni_natives.*`); log messages come
from the `JNI Native Map` logger.

## Features

### Method tables

Every non-code data section (every non-executable segment when the view has
no sections) is read in overlapping windows for `{name, signature, fnPtr}`
triples. The function pointer must point into executable memory (on 32-bit
ARM the Thumb bit selects Thumb code; elsewhere an odd address is an
ordinary function address). The name must be a JVM method name (JVMS 4.2.2,
printable, no `. ; [ / < >`) and the signature a JVM method descriptor
(JVMS 4.3.3, with the legacy `!` fast-native prefix accepted and reported).
Names and signatures are read as modified UTF-8. A table is a run of entries
three pointers apart. A string that many slots point at is read once.

### Packed relocations

In an ELF view the plugin reads the file's Android packed relocations (APS2
in `DT_ANDROID_REL` and `DT_ANDROID_RELA`) and its RELR relocations
(`DT_RELR` and `DT_ANDROID_RELR`) from the program headers and the dynamic
table. With `--pack-dyn-relocs=android` on aarch64 and x86-64 the table
pointers are zero in the file and exist only in the relocations;
implicit-addend sources (RELR, armv7 APS2) matter when the view is rebased.
The values are used only to read the tables, never written to the view. For
each source the plugin samples up to 64 slots: when the view already holds
the relocated values (for example after another tool applied them) the
source is reported as "already applied by the view" and the view's values
are used. Relative relocations and absolute pointer relocations against
defined dynamic symbols are supported on aarch64, x86-64, armv7, x86 and
RISC-V.

### `RegisterNatives` calls

The plugin reads the Medium Level IL (SSA form) of the functions that
reference a table and of the functions they call, of `JNI_OnLoad` and its
callees (three calls deep), and of the callers of known wrappers. In that IL
it looks for calls through the JNIEnv function table slot of
`RegisterNatives` (215 times the pointer size: `0x6B8` on 64-bit and `0x35C`
on 32-bit targets, as a structure load or as a load of an added offset, also
through a register) and for calls of `_JNIEnv::RegisterNatives`,
`jniRegisterNativeMethods` and `AndroidRuntime::registerNativeMethods`.

The class comes from `FindClass` (slot 6 or `_JNIEnv::FindClass`), through
copies, `NewGlobalRef` and `NewLocalRef`, and from class name pointers stored
in data. A call inside a helper such as
`registerNativeMethods(env, className, methods, n)` is resolved once per
caller (class and table from the same caller), at most two callers up. A
count smaller than the table selects its first entries; several calls may
use one table. A `[className][table]` pointer pair in data gives a class for
a table no resolved call names, labelled as inferred; when several tables
lie back to back, each pair's class covers the entries up to the next table
a pair names (or the count stored right after the pair).

### Exports

`Java_` exports are decoded (`_1`, `_2`, `_3` and `_0xxxx` escapes, `__` long
names; on 32-bit Windows `_Java_...@N`, in Mach-O `_Java_...`). An export
that matches a registered method gets its full prototype; a long name gives
the argument types and keeps the function's return type. Exports are not
renamed.

### Applying the map

Functions that a registration binds and that still have an analysis-default
name get their JNI specification name (the long name when the method is
overloaded). Prototypes such as
`jstring (JNIEnv* env, jobject obj, jstring arg1)` are applied (`__stdcall`
on 32-bit Windows), tables are typed as `JNINativeMethod[n]`, and data
references go from each table slot to its string and function.
`[jni-natives]` comments are merged at the table entries, the functions and
the call sites, and each function gets a `JNI Native` tag.

A function that several methods share is not renamed and gets a prototype
only when all their signatures agree. Imports, stubs and external functions
are listed but not changed. A call through slot 215 whose table argument is
not a constant (a C++ virtual call looks the same) is listed in the report
but gets no comment.

### Report

A Markdown report lists every method with its class, signature, function,
JNI name and where it came from, the registrations, the calls that could not
be resolved and why, shared or conflicting functions, the tables, the
relocation sources and what was applied.

### Types

The JNI types already in the view (Binary Ninja's own, loaded by its JNI
support, or yours) are used. Only names the view lacks are defined, from a
minimal set of declarations written from the JNI specification's type
tables. When the view's `jlong` is not 8 bytes wide, `int64_t` is used for
`long` values and the report says so.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or copy (or clone) this repository into the Binary Ninja
user plugin directory (`Plugins > Open Plugin Folder...`) and restart Binary
Ninja. It needs Binary Ninja build 10601 or later with Python 3 and no other
packages.

## Usage

| Command | What it does |
|---|---|
| Plugins > JNI Native Map > Map Native Methods | Maps every native method of the view and applies names, prototypes, table types, data references, comments and tags; shows the report when `showReport` is on. |
| Plugins > JNI Native Map > Show Report (No Changes) | Runs the same analysis and shows the report without changing the view. |
| Plugins > JNI Native Map > Map Table Here | (also in the address context menu) Reads the table that starts at the address, with relaxed method name rules and at most 4096 entries, resolves the registrations of that table in the code that references it and in the functions that code calls (a `registerNativeMethods`-style helper), and applies the result. For tables the automatic search does not accept. |

Notes:

- The commands run as a background task with Cancel; cancelling while
  changes are applied undoes them, and the changes of one command are a
  single undo step.
- Running a command again is safe: only `[jni-natives]` comment lines are
  replaced, and tags are not duplicated. The plugin records each name,
  prototype and table type it applied, and a later run changes one only
  while it is still exactly what the plugin applied: names you gave,
  prototypes you set and tables you typed, also after a run, are kept.
- Run it after the initial analysis has finished, so that the functions and
  their IL exist.

## Settings

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `jni_natives.nameFunctions` | Name native functions | true | Name the functions a registration binds with their JNI specification names (analysis-default names only). |
| `jni_natives.typeFunctions` | Apply prototypes | true | Apply C prototypes built from the method signatures. |
| `jni_natives.typeTables` | Type method tables | true | Type each table as a `JNINativeMethod` array. |
| `jni_natives.tagFunctions` | Tag native functions | true | Add a `JNI Native` tag to every native function. |
| `jni_natives.showReport` | Show report | true | Show the report after Map Native Methods. |
| `jni_natives.maxScanMiB` | Data scan limit (MiB) | 512 | Stop searching data for tables after this many MiB (1 to 4096). The view itself is read up to 512 MiB (and at most four times the file size plus 1 MiB), so a larger value has no further effect. |

## Scripting

A run stores what it applied in the view metadata under `jni_natives.state`
(`version` is `2`; treat anything else as absent). Each part maps a hex
address string to the name, prototype or table type as applied:

```python
state = bv.query_metadata("jni_natives.state")
state["named"]["0x4484"]   # "Java_com_example_jni_Native_add"
state["typed"], state["tables"]
```

The analysis in `jni_natives.core` works without Binary Ninja, for example on
an ELF file (the file is mapped as a loader maps it, with every relocation
source including plain `DT_RELA` and `DT_REL`):

```python
from jni_natives.core import bind, elf, relocs, scan

data = open("libnative.so", "rb").read()
read = lambda offset, size: data[offset:offset + size]
info = elf.parse_elf(read, len(data))
image = elf.map_image(info, read)
overlay, summary = relocs.overlay_for_elf(info, read, image, 0, plain=True)
image = image.with_overlay(overlay)
for method in bind.build_map(image, scan.find_tables(image, None).tables).methods:
    print(method.method, method.signature, hex(method.function))
```

## Limitations

- Only what the binary holds as data or constants is recovered. Names or
  signatures decrypted at run time, tables built on the stack, classes
  obtained from `GetObjectClass` or other run-time values, and registrations
  reached only through function pointers are not resolved; such calls are
  listed with the reason, and the tables they use are still listed with an
  unknown class.
- A method whose class is unknown is commented and tagged but not renamed,
  because its JNI name depends on the class.
- The second parameter is typed `jobject` for every method: a table does not
  say whether a method is static (`jclass` is the same C type).
- Android `@CriticalNative` methods (registered through `RegisterNatives`
  in framework libraries such as `libandroid_runtime.so`) take neither
  `JNIEnv*` nor `jclass`, and the method signature does not say so: the
  prototype applied to them is wrong (every parameter is shifted by two).
  `@FastNative` and the legacy `!` signatures are handled.
- Helper parameters are followed at most two callers up and 64 callers per
  function; at most 4096 functions are read, and the data search stops at
  the scan limit. The report notes every limit that was reached, and its
  counts then read "at least N". Functions whose IL cannot be read are
  listed as unresolved registrations.
- A relocation source with bad data after its first relocations keeps the
  relocations decoded before it (the report says where decoding stopped).
- Plain `DT_RELA` and `DT_REL` relocations are left to Binary Ninja's
  loader. A relocation source is read for at most four relocations per
  pointer slot of the image (plus 65536), each slot is taken once, and runs
  of relocations that read no bytes are counted without being walked; the
  report says when a source was cut short.
- On armv7, `jfloat` and `jdouble` parameters follow the view's default
  calling convention, while Android passes them as integers (softfp).
- APK and DEX files are not read.

## Prior art

Others mapped Java native methods to their C functions first and shared their work openly, and this plugin is grateful to them:

- [JNIAnalyzer](https://github.com/Ayrx/binja-JNIAnalyzer) by Terry Chia (Ayrx; MIT license) is a Binary Ninja plugin. It imports JNI method signatures from an APK, analyzes the RegisterNatives calls of a chosen function, and imports traces from his Frida script [trace_registernatives](https://github.com/Ayrx/trace_registernatives). His [JNIAnalyzer scripts for Ghidra](https://github.com/Ayrx/JNIAnalyzer) do the same work in Ghidra.
- [JNIAtlas](https://github.com/nyxFault/JNIAtlas) by nyxFault (MIT license) is a Binary Ninja plugin that maps the native methods of an APK to `Java_` exports and lists a library's JNI entry points.
- Binary Ninja's built-in JNI support by Vector 35 (the `analysis.jni.applyTypes` setting and its bundled JNI types) types `Java_` and `JNI_` functions. This plugin uses those types whenever the view has them.
- The [LIEF](https://github.com/lief-project/LIEF) project by Romain Thomas (Apache-2.0 license) has a Binary Ninja plugin that processes `DT_ANDROID_RELA` and `DT_RELR` relocations and types `JNI_OnLoad`. When those relocations are already applied in the view, this plugin reads the relocated values from the view.
- [ghidra-jni-autotyper](https://github.com/FranciscoSalesCarvalho/ghidra-jni-autotyper) by Francisco Sales Carvalho (Apache-2.0 license, for Ghidra) and [JNISleuth-MCP](https://github.com/nighthawkk/JNISleuth-MCP) by nighthawkk (Apache-2.0 license, for Ghidra and IDA Pro) recover JNINativeMethod tables and RegisterNatives registrations in those tools.
- Also: [JNIDA](https://github.com/applicazza/JNIDA) by applicazza (MIT license) for IDA Pro, [jni_helper](https://github.com/evilpan/jni_helper) by evilpan, [demangle](https://github.com/r0ny123/demangle) by r0ny123 (MIT license), the Frida tools [jnitrace](https://github.com/chame1eon/jnitrace) by chame1eon (MIT license) and [fridaRegstNtv](https://github.com/deathmemory/fridaRegstNtv) by deathmemory, and the RegisterNatives recovery in JEB by PNF Software.

This plugin searches every data section of the library for JNINativeMethod tables. Where the view does not hold the pointers, it reads them from Android packed and RELR relocations. It resolves RegisterNatives calls on 32-bit and 64-bit targets and builds C prototypes from the method descriptors.

No code from these projects is used. This implementation follows the public Java Native Interface Specification, the Java Virtual Machine Specification, and the documentation of the ELF and Android packed relocation formats. This plugin is not affiliated with or endorsed by any of these projects or their authors, by PNF Software, Oracle or Google, or by Vector 35.

## Development

The core in `jni_natives/core/` uses only the Python standard library. The
tests replace Binary Ninja with a stub of its Python API
(`tests/fake_binaryninja`), so no Binary Ninja installation is needed:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

In the analysis every read is bounds-checked, counts and sizes from the file
are checked against caps before use, strings and tables are decoded once per
address, and long loops poll Cancel. `tests/test_core_fuzz.py` gives each
core parser at least 2000 seeded mutated inputs (bit flips, truncation,
appended junk, inflated length fields) and checks that a parser raises only
`ParseError` and that the scanner and the map builder raise nothing.

The test libraries in `tests/data` (see `tests/data/PROVENANCE.md`) were built
for these tests from `tests/data/src/jni_table.c` with clang and ld.lld
(`tests/data/src/build.sh`), without a C library; the other test inputs are
synthetic ELF files and views that the tests build in memory
(`tests/elfgen.py`, `tests/jniviews.py`). Tests that need something outside
the repository are skipped unless an environment variable turns them on:

| Variable | Effect |
|---|---|
| `JNI_NATIVES_SAMPLES` | A directory: runs the core analysis over every ELF file below it and checks that it finishes without errors (with `JNI_NATIVES_PERF` also set, within a CPU-time limit). |
| `JNI_NATIVES_PERF` | `1`: turns on the CPU-time regression guards (50 ms per fuzz case, the fuzz module budget, and the scan, bind, relocation and sample-run limits); by default no elapsed time is asserted. |
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stub with its sources (the usual install locations are tried without it). |

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license), copied
  unmodified as its header invites; its notice is in `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and contains no code
  of Binary Ninja, but it repeats names, signatures and enumeration values of the Binary
  Ninja Python API ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api),
  MIT license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.
- The JNI and JVM facts in `jni_natives/core/jni.py` (type names, descriptor grammar, function
  table indexes, name mangling) come from the public specifications; no header or code of
  any JDK or SDK is included.
- The test data contains no third-party code or data (`tests/data/PROVENANCE.md`).

MIT, see [LICENSE](LICENSE).
