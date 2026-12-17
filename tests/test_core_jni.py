from __future__ import annotations

import pytest

from jni_natives.core import jni
from jni_natives.core.errors import LimitError, ParseError
from jni_natives.core.model import MethodDescriptor


# --------------------------------------------------------------------------- descriptors

VALID = [
    ("()V", (), "V"),
    ("(ZBCSIJFD)V", ("Z", "B", "C", "S", "I", "J", "F", "D"), "V"),
    ("(II)I", ("I", "I"), "I"),
    ("(Ljava/lang/String;)Ljava/lang/String;", ("Ljava/lang/String;",), "Ljava/lang/String;"),
    ("([I[[Ljava/lang/Object;)[B", ("[I", "[[Ljava/lang/Object;"), "[B"),
    ("(JD)J", ("J", "D"), "J"),
    ("(La/b$c;Lkotlin-x/Y;)Z", ("La/b$c;", "Lkotlin-x/Y;"), "Z"),
    ("(LA;)LA;", ("LA;",), "LA;"),
]


@pytest.mark.parametrize("text, params, ret", VALID)
def test_valid_descriptors(text, params, ret):
    desc = jni.parse_method_descriptor(text)
    assert (desc.params, desc.ret, desc.fast) == (params, ret, False) and desc.text == text


INVALID = ["", "V", "(", "()", "(I", "(V)V", "()VV", "(Q)V", "(L;)V", "(Ljava/lang/String)V", "(La//b;)V",
           "(La.b;)V", "(La[b;)V", "(I)[", "(I)[V", "([)V", "()L;", "( I)V", "(I) V", "!!(I)V", "(Lx\ty;)V"]


@pytest.mark.parametrize("text", INVALID)
def test_invalid_descriptors(text):
    with pytest.raises(ParseError):
        jni.parse_method_descriptor(text)


def test_fast_native_prefix():
    desc = jni.parse_method_descriptor("!(I)V")
    assert desc.fast and desc.params == ("I",) and desc.text == "!(I)V"
    with pytest.raises(ParseError, match="fast-native"):
        jni.parse_method_descriptor("!(I)V", allow_fast=False)


def test_parameter_slot_limit_counts_long_and_double_twice():
    assert len(jni.parse_method_descriptor("(" + "I" * 255 + ")V").params) == 255
    assert len(jni.parse_method_descriptor("(" + "J" * 127 + "I)V").params) == 128
    with pytest.raises(LimitError):
        jni.parse_method_descriptor("(" + "I" * 256 + ")V")
    with pytest.raises(LimitError):
        jni.parse_method_descriptor("(" + "D" * 128 + ")V")


def test_array_dimension_limit():
    assert jni.parse_method_descriptor("(" + "[" * 255 + "I)V").params[0].count("[") == 255
    with pytest.raises(LimitError):
        jni.parse_method_descriptor("(" + "[" * 256 + "I)V")


def test_descriptor_length_limit_and_type():
    with pytest.raises(LimitError):
        jni.parse_method_descriptor("(" + "I" * 5000 + ")V")
    with pytest.raises(TypeError):
        jni.parse_method_descriptor(b"(I)V")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- names


@pytest.mark.parametrize("name, ok", [("add", True), ("getValue-impl", True), ("$jacocoInit", True), ("_", True),
                                      ("λx", True), ("<init>", False), ("a.b", False), ("a;b", False),
                                      ("a[b", False), ("a/b", False), ("", False), ("tab\t", False), ("x" * 1025, False),
                                      (5, False)])
def test_method_names(name, ok):
    assert jni.is_method_name(name) is ok


def test_lenient_method_names_only_need_printable_text():
    assert jni.is_method_name("a.b<c>", lenient=True) and not jni.is_method_name("a\x01", lenient=True)


@pytest.mark.parametrize("name, ok", [("com/example/jni/Native", True), ("Native", True), ("a/b$C", True),
                                      ("[Ljava/lang/String;", True), ("[[I", True), ("[I x", False), ("[", False),
                                      ("com.example.Native", False), ("a//b", False), ("/a", False), ("a/", False),
                                      ("", False), ("a;b", False), ("a\nb", False), (None, False)])
def test_class_names(name, ok):
    assert jni.is_class_name(name) is ok


# --------------------------------------------------------------------------- modified UTF-8


def test_modified_utf8():
    assert jni.decode_mutf8(b"abc") == "abc"
    assert jni.decode_mutf8(b"a\xc0\x80b") == "a\0b"
    assert jni.decode_mutf8("é€".encode("utf-8")) == "é€"
    # U+1F600 as a surrogate pair of two three-byte sequences
    assert jni.decode_mutf8(b"\xed\xa0\xbd\xed\xb8\x80") == "\U0001F600"


@pytest.mark.parametrize("raw, message", [
    (b"a\x00", "NUL"),
    (b"\xf0\x9f\x98\x80", "lead byte"),
    (b"\x80", "lead byte"),
    (b"\xc3", "truncated"),
    (b"\xe2\x82", "truncated"),
    (b"\xc3\x28", "continuation"),
    (b"\xc1\x81", "overlong"),
    (b"\xe0\x81\x81", "overlong"),
    (b"\xed\xa0\xbd", "unpaired"),
    (b"\xed\xb8\x80x", "unpaired"),
])
def test_bad_modified_utf8(raw, message):
    with pytest.raises(ParseError, match=message):
        jni.decode_mutf8(raw)


def test_modified_utf8_length_limit():
    with pytest.raises(LimitError):
        jni.decode_mutf8(b"a" * 5000)
    assert jni.decode_mutf8(b"a" * 10, limit=10) == "a" * 10


# --------------------------------------------------------------------------- C types and prototypes


@pytest.mark.parametrize("field, ctype", [
    ("Z", "jboolean"), ("B", "jbyte"), ("C", "jchar"), ("S", "jshort"), ("I", "jint"), ("J", "jlong"),
    ("F", "jfloat"), ("D", "jdouble"), ("V", "void"), ("Ljava/lang/String;", "jstring"),
    ("Ljava/lang/Class;", "jclass"), ("Ljava/lang/Throwable;", "jthrowable"), ("Ljava/lang/Exception;", "jobject"),
    ("Lfoo/Bar;", "jobject"), ("[Z", "jbooleanArray"), ("[B", "jbyteArray"), ("[C", "jcharArray"),
    ("[S", "jshortArray"), ("[I", "jintArray"), ("[J", "jlongArray"), ("[F", "jfloatArray"),
    ("[D", "jdoubleArray"), ("[Ljava/lang/String;", "jobjectArray"), ("[[I", "jobjectArray"),
])
def test_c_types(field, ctype):
    assert jni.c_type(field) == ctype


@pytest.mark.parametrize("field", ["Q", "[", "L;", "", "X"])
def test_c_type_rejects_non_descriptors(field):
    with pytest.raises(ValueError):
        jni.c_type(field)


def test_prototype_rendering():
    proto = jni.prototype(jni.parse_method_descriptor("(JD)J"))
    assert proto.render("f") == "jlong f(JNIEnv* env, jobject obj, jlong arg1, jdouble arg2)"
    stdcall = jni.prototype(jni.parse_method_descriptor("(Ljava/lang/String;)V"), stdcall=True)
    assert stdcall.render("g") == "void __stdcall g(JNIEnv* env, jobject obj, jstring arg1)"
    narrow = jni.prototype(jni.parse_method_descriptor("([JJ)J"), jlong_type="int64_t")
    assert narrow.render("h") == "int64_t h(JNIEnv* env, jobject obj, jlongArray arg1, int64_t arg2)"
    keep = jni.prototype(MethodDescriptor(("I",), "V"), keep_return=True)
    assert keep.ret == "" and keep.render("k", "jint") == "jint k(JNIEnv* env, jobject obj, jint arg1)"


# --------------------------------------------------------------------------- names (mangling)


@pytest.mark.parametrize("cls, method, args, short, long", [
    ("com/example/jni/Native", "add", "II", "Java_com_example_jni_Native_add", "Java_com_example_jni_Native_add__II"),
    ("a/b_c", "x_y", "Ljava/lang/String;", "Java_a_b_1c_x_1y", "Java_a_b_1c_x_1y__Ljava_lang_String_2"),
    ("p/Outer$Inner", "m", "[I", "Java_p_Outer_00024Inner_m", "Java_p_Outer_00024Inner_m___3I"),
    ("p/Cls", "getValue-impl", "", "Java_p_Cls_getValue_0002dimpl", "Java_p_Cls_getValue_0002dimpl__"),
    ("p/Ünï", "naïve", "", "Java_p__000dcn_000ef_na_000efve", "Java_p__000dcn_000ef_na_000efve__"),
    ("p/C", "_x", "I", "Java_p_C__1x", "Java_p_C__1x__I"),
    ("p/C", "\U0001F600", "", "Java_p_C__0d83d_0de00", "Java_p_C__0d83d_0de00__"),
])
def test_mangle_and_decode_round_trip(cls, method, args, short, long):
    assert jni.mangle(cls, method) == short
    assert jni.mangle(cls, method, args) == long
    decoded = jni.decode_export(short, 0x1000)
    assert decoded is not None and (decoded.class_name, decoded.method, decoded.arg_descriptor) == (cls, method, None)
    assert decoded.address == 0x1000 and decoded.symbol == short
    decoded = jni.decode_export(long)
    assert decoded is not None and (decoded.class_name, decoded.method, decoded.arg_descriptor) == (cls, method, args)


def test_method_name_with_a_slash_is_escaped_as_a_character():
    assert jni.mangle("a/B", "x/y") == "Java_a_B_x_0002fy"


def test_pe_x86_decoration():
    decoded = jni.decode_export("_Java_com_example_Native_add@16", pe_x86=True)
    assert (decoded.class_name, decoded.method, decoded.symbol) == ("com/example/Native", "add",
                                                                     "_Java_com_example_Native_add@16")
    assert jni.decode_export("_Java_com_example_Native_add@16") is None
    exact = jni.decode_export("_Java_com_example_Native_add__II@16", pe_x86=True)
    assert exact is not None and exact.class_name == "com/example/Native" and exact.arg_descriptor == "II"
    assert jni.decode_export("_Java_a_B_m@x", pe_x86=True) is None
    assert jni.decode_export("Java_a_B_m@8", pe_x86=True).method == "m"


@pytest.mark.parametrize("symbol", [
    "JNI_OnLoad", "Java_", "Java_Foo", "Java_a__", "Java_a_b_", "Java_a_b__Q", "Java_a_b__I__I", "Java_a_b_0zz12",
    "Java_a_b-c", "Java_a__b", "Java_a_b_0d83d", "Java_a_b___0d83d", "Java_a_b_0003c_init_0003e", None, "x" * 9000,
])
def test_non_jni_names(symbol):
    assert jni.decode_export(symbol) is None


def test_decode_default_package_and_escapes():
    decoded = jni.decode_export("Java_Main_run")
    assert decoded.class_name == "Main" and decoded.method == "run"
    decoded = jni.decode_export("Java_a_B_m__I_3Ljava_lang_Object_2")
    assert decoded.arg_descriptor == "I[Ljava/lang/Object;"


# --------------------------------------------------------------------------- slots, wrappers, fallback types


def test_env_slots():
    assert jni.slot_offset("RegisterNatives", 8) == 0x6B8 and jni.slot_offset("RegisterNatives", 4) == 0x35C
    assert jni.slot_offset("FindClass", 8) == 0x30 and jni.slot_offset("FindClass", 4) == 0x18
    assert jni.slot_offset("NewGlobalRef", 8) == 21 * 8 and jni.slot_offset("NewLocalRef", 4) == 25 * 4
    with pytest.raises(ValueError):
        jni.slot_offset("FindClass", 2)


@pytest.mark.parametrize("name, role, label, as_string", [
    ("jniRegisterNativeMethods", "register", "jniRegisterNativeMethods", True),
    ("j_jniRegisterNativeMethods", "register", "jniRegisterNativeMethods", True),
    ("_jniRegisterNativeMethods", "register", "jniRegisterNativeMethods", True),
    ("jniRegisterNativeMethods@LIBNATIVEHELPER", "register", "jniRegisterNativeMethods", True),
    ("_ZN7android14AndroidRuntime21registerNativeMethodsEP7_JNIEnvPKcPK15JNINativeMethodi", "register",
     "AndroidRuntime::registerNativeMethods", True),
    ("android::AndroidRuntime::registerNativeMethods(_JNIEnv*, char const*, JNINativeMethod const*, int)",
     "register", "AndroidRuntime::registerNativeMethods", True),
    ("_ZN7_JNIEnv15RegisterNativesEP7_jclassPK15JNINativeMethodi", "register", "_JNIEnv::RegisterNatives", False),
    ("__ZN7_JNIEnv15RegisterNativesEP7_jclassPK15JNINativeMethodi", "register", "_JNIEnv::RegisterNatives", False),
    ("_JNIEnv::RegisterNatives(_jclass*, JNINativeMethod const*, int)", "register", "_JNIEnv::RegisterNatives",
     False),
    ("_ZN7_JNIEnv9FindClassEPKc", "findclass", "_JNIEnv::FindClass", False),
    ("_JNIEnv::FindClass", "findclass", "_JNIEnv::FindClass", False),
    ("_ZN7_JNIEnv12NewGlobalRefEP8_jobject", "ref", "_JNIEnv::NewGlobalRef", False),
    ("_JNIEnv::NewLocalRef(_jobject*)", "ref", "_JNIEnv::NewLocalRef", False),
    ("_ZN7_JNIEnv14GetObjectClassEP8_jobject", "objectclass", "_JNIEnv::GetObjectClass", False),
])
def test_wrapper_roles(name, role, label, as_string):
    spec = jni.wrapper_role(name)
    assert spec is not None and (spec.role, spec.label, spec.class_is_string) == (role, label, as_string)
    assert (spec.clazz, spec.methods, spec.count) == (1, 2, 3)


@pytest.mark.parametrize("name", ["registerNativeMethods", "RegisterNatives", "memcpy", "", None, "x" * 5000,
                                  "my_JNIEnv::RegisterNativesX"])
def test_non_wrappers(name):
    assert jni.wrapper_role(name) is None


def test_fallback_types_are_complete_and_ordered():
    assert set(jni.TYPE_NAMES) >= {"jint", "jlong", "jstring", "jobjectArray", "JNIEnv", "JNINativeMethod"}
    source = jni.fallback_source(["jclass", "jobject", "JNINativeMethod"])
    lines = source.split("\n")
    assert lines == ["typedef void* jobject;", "typedef jobject jclass;",
                     "struct JNINativeMethod { char* name; char* signature; void* fnPtr; };"]
    assert jni.fallback_source([]) == ""
    with pytest.raises(ValueError):
        jni.fallback_source(["jfoo"])
    every = {jni.c_type(f) for f in ("Z", "B", "C", "S", "I", "J", "F", "D", "Ljava/lang/String;",
                                     "Ljava/lang/Class;", "Ljava/lang/Throwable;", "LX;", "[Z", "[B", "[C", "[S",
                                     "[I", "[J", "[F", "[D", "[LX;")}
    assert every <= set(jni.TYPE_NAMES)


def test_mach_o_exports_carry_an_underscore():
    decoded = jni.decode_export("_Java_com_example_Foo_bar", 0x10, macho=True)
    assert (decoded.class_name, decoded.method, decoded.symbol) == ("com/example/Foo", "bar",
                                                                    "_Java_com_example_Foo_bar")
    assert jni.decode_export("_Java_com_example_Foo_bar") is None
    assert jni.decode_export("Java_com_example_Foo_bar", macho=True).method == "bar"
    assert jni.decode_export("_Java_a_B_m@8", macho=True) is None  # the @N decoration is Windows only


@pytest.mark.parametrize("cls, method, args, long", [
    ("a/B", "m", "Lcom/_x/Y;", "Java_a_B_m__Lcom__1x_Y_2"),
    ("a/B", "m", "ILp/_0/Q;", "Java_a_B_m__ILp__10_Q_2"),
    ("a/B", "m", "[Lp/ü/Q;", "Java_a_B_m___3Lp__000fc_Q_2"),
])
def test_argument_packages_that_start_with_an_escape(cls, method, args, long):
    assert jni.mangle(cls, method, args) == long
    decoded = jni.decode_export(long)
    assert decoded is not None and (decoded.class_name, decoded.method, decoded.arg_descriptor) == (cls, method, args)
    assert jni.decode_export("Java_a_B_m__Lcom__x_Y_2") is None  # a bare "__" inside the arguments
