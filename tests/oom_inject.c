/* Test-only LD_PRELOAD shim: fail one worker FFT allocation after Python arms it. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static pthread_once_t once32 = PTHREAD_ONCE_INIT, once64 = PTHREAD_ONCE_INIT;
static void *(*real32)(size_t), *(*real64)(size_t);
static atomic_int failed = 0;
static void init32(void) {
    void *h = dlopen("libfftw3f.so.3", RTLD_NOW | RTLD_LOCAL);
    real32 = h ? dlsym(h, "fftwf_malloc") : NULL;
    if (!real32) abort();
}
static void init64(void) {
    void *h = dlopen("libfftw3.so.3", RTLD_NOW | RTLD_LOCAL);
    real64 = h ? dlsym(h, "fftw_malloc") : NULL;
    if (!real64) abort();
}
static int should_fail(const char *precision) {
    const char *arm = getenv("BEAM_TEST_FAIL_WORKER_FFT");
    return arm && strcmp(arm, precision) == 0 && omp_in_parallel() &&
           omp_get_thread_num() == 1 && !atomic_exchange(&failed, 1);
}
void *fftwf_malloc(size_t size) {
    pthread_once(&once32, init32);
    return should_fail("f32") ? NULL : real32(size);
}
void *fftw_malloc(size_t size) {
    pthread_once(&once64, init64);
    return should_fail("f64") ? NULL : real64(size);
}
