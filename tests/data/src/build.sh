#!/bin/sh
# Rebuilds the seven test libraries in tests/data from jni_table.c with clang and ld.lld 21
# (Ubuntu clang version 21.1.8, LLD 21.1.8). No system headers, no C library and no start
# files are linked (-nostdlib), and -Wl,-s drops the symbol table, so the outputs hold only
# the code and data of jni_table.c plus the linker's own dynamic sections.
# Usage: sh build.sh <output directory>; then gzip -9n each .so and refresh fixtures.json.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?output directory}
mkdir -p "$out"
cd "$out"
cp "$here/jni_table.c" jni_table.c
CFLAGS="-O2 -fPIC -shared -nostdlib -fuse-ld=lld -Wl,-s"
# Android packed relocations (APS2 in DT_ANDROID_RELA, explicit addends)
clang --target=aarch64-linux-android29 $CFLAGS -Wl,--pack-dyn-relocs=android jni_table.c -o a64_aps2.so
clang --target=x86_64-linux-android29 $CFLAGS -Wl,--pack-dyn-relocs=android jni_table.c -o x64_aps2.so
# Android packed relocations on armv7 (APS2 in DT_ANDROID_REL, implicit addends)
clang --target=armv7a-linux-androideabi29 $CFLAGS -Wl,--pack-dyn-relocs=android jni_table.c -o arm_aps2.so
# The same in Thumb-2 (the NDK default for armeabi-v7a): the function pointers carry the Thumb bit
clang --target=armv7a-linux-androideabi29 -mthumb $CFLAGS -Wl,--pack-dyn-relocs=android jni_table.c -o arm_thumb_aps2.so
# The driver default for API 28 and later: --pack-dyn-relocs=relr --use-android-relr-tags
clang --target=aarch64-linux-android29 $CFLAGS jni_table.c -o a64_androidrelr.so
# GNU DT_RELR
clang --target=aarch64-linux-gnu $CFLAGS -Wl,-z,pack-relative-relocs jni_table.c -o a64_gnurelr.so
# Plain DT_RELA, no packing
clang --target=aarch64-linux-android29 $CFLAGS -Wl,--pack-dyn-relocs=none jni_table.c -o a64_plainrela.so
rm jni_table.c
