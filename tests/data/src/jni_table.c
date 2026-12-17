/* Test fixture source for jni-natives, written for this repository (MIT, see LICENSE).
 * A static JNINativeMethod table and a JNI_OnLoad that registers it through the JNIEnv
 * function table (FindClass is slot 6, RegisterNatives slot 215). No headers are used:
 * the types are declared here so that the build needs no SDK. See build.sh. */

typedef struct { const char *name; const char *signature; void *fnPtr; } JNINativeMethod;
typedef void *const *JNIEnvT;
typedef struct { void *r0, *r1, *r2; int (*DestroyJavaVM)(void*); int (*Attach)(void*, void**, void*);
                 int (*Detach)(void*); int (*GetEnv)(void*, void**, int); } JavaVMFns;
typedef const JavaVMFns *JavaVM;

__attribute__((noinline)) static int nat_add(void *env, void *thiz, int a, int b) { return a + b + (int)(long)env; }
__attribute__((noinline)) static void *nat_str(void *env, void *thiz, void *s) { return (char*)s + 1; }
__attribute__((noinline)) static long long nat_long(void *env, void *clazz, long long x, double d) { return x * 3 + (long long)d; }

static const JNINativeMethod gMethods[] = {
    {"add", "(II)I", (void*)nat_add},
    {"echo", "(Ljava/lang/String;)Ljava/lang/String;", (void*)nat_str},
    {"mix", "(JD)J", (void*)nat_long},
};

int JNI_OnLoad(JavaVM *vm, void *reserved) {
    void **env = 0;
    if ((*vm)->GetEnv(vm, (void**)&env, 0x10006) != 0) return -1;
    void *const *fns = *(void *const **)env;
    void *cls = ((void *(*)(void*, const char*))fns[6])(env, "com/example/jni/Native");
    if (!cls) return -1;
    if (((int (*)(void*, void*, const JNINativeMethod*, int))fns[215])(env, cls, gMethods, 3) < 0) return -1;
    return 0x10006;
}
