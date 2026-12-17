# Provenance: test data

Everything in this directory was made for this repository and is covered by its MIT license
(see `LICENSE` at the repository root). It contains no third-party code or data.

* `src/`: `jni_table.c`, the fixture source (a static `JNINativeMethod` table with three
  methods, `add (II)I`, `echo (Ljava/lang/String;)Ljava/lang/String;` and `mix (JD)J`, and a
  `JNI_OnLoad` that registers it for `com/example/jni/Native` through the JNIEnv function
  table), and `build.sh`, the exact clang and ld.lld commands that build the libraries below.
  The source declares its own types and includes no header.
* The seven libraries were built from `src/jni_table.c` with Ubuntu clang 21.1.8 and LLD 21.1.8
  (`-O2 -fPIC -shared -nostdlib -fuse-ld=lld -Wl,-s`, so no C library, start files or symbol
  table are linked in) and compressed with gzip (no file name, time stamp 0). Besides the code
  and data of `jni_table.c` they hold only what the linker writes (headers, the dynamic
  section, the relocations, the `.comment` text naming the compiler and linker):
  * `a64_aps2.so.gz`: aarch64, Android packed relocations (`--pack-dyn-relocs=android`, APS2 in
    `DT_ANDROID_RELA`); the table's pointers are zero in the file.
  * `x64_aps2.so.gz`: x86-64, the same packing.
  * `arm_aps2.so.gz`: armv7, APS2 in `DT_ANDROID_REL` (implicit addends).
  * `arm_thumb_aps2.so.gz`: the same in Thumb-2 (`-mthumb`, the NDK default for armeabi-v7a), so
    the function pointers in the table carry the Thumb bit; it also imports `__aeabi_d2lz`, which
    the compiler calls for the `double` to `long` conversion.
  * `a64_androidrelr.so.gz`: aarch64 for Android API 29, the driver default
    (`--pack-dyn-relocs=relr --use-android-relr-tags`, `DT_ANDROID_RELR`).
  * `a64_gnurelr.so.gz`: aarch64-linux-gnu with `-z pack-relative-relocs` (`DT_RELR`).
  * `a64_plainrela.so.gz`: aarch64 with `--pack-dyn-relocs=none` (plain `DT_RELA`).
* `fixtures.json`: the SHA-256 and size of each uncompressed library (checked by
  `tests/test_engineering_rules.py`) and what each must yield: the table address, the three
  entries and their function addresses, as llvm-readelf 21 lists the relocations of the files.
