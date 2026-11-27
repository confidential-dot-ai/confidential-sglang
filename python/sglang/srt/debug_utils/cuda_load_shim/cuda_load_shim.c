// LD_PRELOAD shim: log CUDA module and kernel loads after a "serving" mark.
//
// Under Confidential Computing a runtime module load blocks behind any GPU
// stream that waits on another process (a ring wait, a pending NCCL recv, a
// spinning kernel) while it holds the driver lock. This shim makes such loads
// visible: it wraps cuModuleLoad*, cuLibraryLoad*, cuLibraryGetKernel and
// cuKernelGetFunction, logs an "enter" line before the real call (so a call
// that never returns still shows) and an "exit" line with the time spent, and
// can fail such a load once the process is serving.
//
// cuKernelSetAttribute and cuFuncSetAttribute are wrapped too (a lazily loaded
// kernel loads at its first attribute set: cublasLtTSSMatmul hung there), but
// logged only the first time a kernel or function is seen, as is
// cuKernelGetFunction; their lines name the kernel (cuKernelGetName,
// cuFuncGetName).
//
// It intercepts three ways in: direct calls (a library linked with -lcuda, such
// as Triton's launcher), dlsym() lookups on a dlopen'd libcuda, and
// cuGetProcAddress (the CUDA runtime, also when linked statically into cuBLAS,
// resolves every driver entry point through it, after a dlsym of
// cuGetProcAddress itself). An untracked dlsym tail-calls glibc's, so its
// caller-relative lookups (RTLD_NEXT) still see the original caller.
//
// Environment (read once):
//   SGLANG_CUDA_LOAD_SHIM_LOG  a directory (made at the first line, never before
//                              the serving mark unless _ALL): lines go to
//                              <dir>/cuda-loads.<pid> (else stderr)
//   SGLANG_CUDA_LOAD_SHIM_ALL  1: log before the serving mark too
//   SGLANG_CUDA_LOAD_SHIM_FAIL abort | error: a load after the mark aborts the
//                              process, or returns CUDA_ERROR_NOT_PERMITTED (800)
//   SGLANG_CUDA_LOAD_SHIM_BACKTRACE 1: a native backtrace (dladdr names) after
//                              each enter line logged
// Exported for the Python side (sglang.srt.debug_utils.module_load_watch):
//   sglang_cuda_load_shim_set_serving(int), sglang_cuda_load_shim_count(int after),
//   sglang_cuda_load_shim_note(const char *line)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

typedef int CUresult;
typedef void *(*dlsym_fn)(void *, const char *);

#define CUDA_ERROR_NOT_PERMITTED 800

static dlsym_fn real_dlsym;
static pthread_once_t init_once = PTHREAD_ONCE_INIT;
static pthread_once_t log_once = PTHREAD_ONCE_INIT;
static int log_fd = 2;
static int log_all;
static int fail_mode;  // 0 off, 1 abort, 2 error
static int log_backtrace;
static atomic_int serving;
static atomic_long count_before, count_after;

static void init(void) {
  real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
  if (!real_dlsym) real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
  if (!real_dlsym) real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17");
  const char *all = getenv("SGLANG_CUDA_LOAD_SHIM_ALL");
  log_all = all && strcmp(all, "1") == 0;
  const char *bt = getenv("SGLANG_CUDA_LOAD_SHIM_BACKTRACE");
  log_backtrace = bt && strcmp(bt, "1") == 0;
  const char *fail = getenv("SGLANG_CUDA_LOAD_SHIM_FAIL");
  if (fail && strcmp(fail, "abort") == 0) fail_mode = 1;
  if (fail && strcmp(fail, "error") == 0) fail_mode = 2;
}

static inline void ensure_init(void) { pthread_once(&init_once, init); }

// mkdir -p; the log directory is the shim's own, never a directory another
// program creates (a launcher that refuses an existing output directory).
static void make_dirs(char *path) {
  for (char *p = path + 1; *p; p++) {
    if (*p != '/') continue;
    *p = 0;
    mkdir(path, 0755);
    *p = '/';
  }
  mkdir(path, 0755);
}

// Opened at the first line written, so a process that never logs leaves nothing.
static void open_log(void) {
  const char *dir = getenv("SGLANG_CUDA_LOAD_SHIM_LOG");
  if (!dir || !*dir) return;
  char path[4096];
  snprintf(path, sizeof path, "%s", dir);
  make_dirs(path);
  snprintf(path, sizeof path, "%s/cuda-loads.%d", dir, (int)getpid());
  int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (fd >= 0) log_fd = fd;
}

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void emit(const char *fmt, ...) {
  char line[1024];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(line, sizeof line - 1, fmt, ap);
  va_end(ap);
  if (n < 0) return;
  if (n > (int)sizeof line - 2) n = sizeof line - 2;
  line[n++] = '\n';
  pthread_once(&log_once, open_log);
  ssize_t ignored = write(log_fd, line, (size_t)n);
  (void)ignored;
}

// --- tracked entry points ------------------------------------------------------

enum {
  T_MODULE_LOAD,
  T_MODULE_LOAD_DATA,
  T_MODULE_LOAD_DATA_EX,
  T_MODULE_LOAD_FAT_BINARY,
  T_LIBRARY_LOAD_DATA,
  T_LIBRARY_LOAD_FROM_FILE,
  T_LIBRARY_GET_KERNEL,
  T_KERNEL_GET_FUNCTION,
  T_KERNEL_SET_ATTRIBUTE,
  T_FUNC_SET_ATTRIBUTE,
  T_GET_PROC_ADDRESS,
  T_GET_PROC_ADDRESS_V2,
  T_COUNT
};

static const char *const names[T_COUNT] = {
    "cuModuleLoad",        "cuModuleLoadData",      "cuModuleLoadDataEx",
    "cuModuleLoadFatBinary", "cuLibraryLoadData",   "cuLibraryLoadFromFile",
    "cuLibraryGetKernel",  "cuKernelGetFunction",   "cuKernelSetAttribute",
    "cuFuncSetAttribute",  "cuGetProcAddress",
    "cuGetProcAddress_v2",
};

static void *_Atomic real_fn[T_COUNT];
static void *wrapper_fn[T_COUNT];

static int tracked(const char *name) {
  for (int i = 0; i < T_COUNT; i++)
    if (strcmp(name, names[i]) == 0) return i;
  return -1;
}

static void *resolve(int which) {
  void *fn = atomic_load(&real_fn[which]);
  if (fn) return fn;
  ensure_init();
  fn = real_dlsym(RTLD_NEXT, names[which]);
  if (!fn) {
    // libcuda loaded RTLD_LOCAL (or not yet): look in it directly.
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_NOLOAD);
    if (h) fn = real_dlsym(h, names[which]);
  }
  if (fn == wrapper_fn[which]) fn = NULL;
  if (fn) atomic_store(&real_fn[which], fn);
  return fn;
}

static void emit_backtrace(void) {
  void *frames[24];
  int n = backtrace(frames, 24);
  char line[2048];
  int used = snprintf(line, sizeof line, "bt");
  for (int i = 2; i < n && used < (int)sizeof line - 64; i++) {  // skip the shim
    Dl_info info;
    if (dladdr(frames[i], &info) && info.dli_fname) {
      const char *base = strrchr(info.dli_fname, '/');
      base = base ? base + 1 : info.dli_fname;
      char *origin = (char *)(info.dli_saddr ? info.dli_saddr : info.dli_fbase);
      used += snprintf(line + used, sizeof line - used, " %s(%s+0x%lx)", base,
                       info.dli_sname ? info.dli_sname : "?",
                       (unsigned long)((char *)frames[i] - origin));
    } else {
      used += snprintf(line + used, sizeof line - used, " %p", frames[i]);
    }
  }
  emit("cuda_load_shim tid=%ld %s", (long)syscall(SYS_gettid), line);
}

// --- first sight of a kernel or function handle (lock-free set) -------------------

#define SEEN_SLOTS (1 << 16)
static void *_Atomic seen[SEEN_SLOTS];

// 1 the first time ``handle`` is seen by entry point ``which`` (a kernel's first
// cuKernelGetFunction and its first cuKernelSetAttribute both count; a full
// table counts as first).
static int first_seen(int which, void *handle) {
  if (!handle) return 1;
  uintptr_t h = (uintptr_t)handle + (uintptr_t)which;  // handles are 8-aligned
  handle = (void *)h;
  size_t i = (size_t)((h >> 4) * 0x9E3779B97F4A7C15ull) & (SEEN_SLOTS - 1);
  for (int probe = 0; probe < 64; probe++, i = (i + 1) & (SEEN_SLOTS - 1)) {
    void *cur = atomic_load(&seen[i]);
    if (cur == handle) return 0;
    if (cur == NULL) {
      void *expected = NULL;
      if (atomic_compare_exchange_strong(&seen[i], &expected, handle)) return 1;
      if (expected == handle) return 0;
    }
  }
  return 1;
}

// Names, through the driver's own getters (not wrapped; absent before 12.3).
static const char *handle_name(const char *getter, void *handle) {
  ensure_init();
  int (*get)(const char **, void *) = NULL;
  void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (h) get = (int (*)(const char **, void *))real_dlsym(h, getter);
  const char *name = NULL;
  if (!get || get(&name, handle) != 0) return NULL;
  return name;
}

static inline int logging(void) {
  ensure_init();
  return atomic_load(&serving) || log_all;
}

// Returns nonzero if the call must not go ahead (fail mode "error").
static int before(int which, const char *detail, uint64_t *t0) {
  ensure_init();
  int after = atomic_load(&serving);
  atomic_fetch_add(after ? &count_after : &count_before, 1);
  *t0 = now_ns();
  if (after || log_all) {
    emit("cuda_load_shim t=%llu tid=%ld serving=%d enter %s %s",
         (unsigned long long)*t0, (long)syscall(SYS_gettid), after, names[which],
         detail ? detail : "");
    if (log_backtrace) emit_backtrace();
  }
  if (after && fail_mode == 1) {
    emit("cuda_load_shim: %s after the serving mark: abort (SGLANG_CUDA_LOAD_SHIM_FAIL)",
         names[which]);
    abort();
  }
  return after && fail_mode == 2;
}

static void after_call(int which, uint64_t t0, CUresult rc) {
  int after = atomic_load(&serving);
  if (after || log_all) {
    uint64_t t1 = now_ns();
    emit("cuda_load_shim t=%llu tid=%ld serving=%d exit %s rc=%d us=%.1f",
         (unsigned long long)t1, (long)syscall(SYS_gettid), after, names[which], rc,
         (t1 - t0) / 1e3);
  }
}

#define WRAP(which, detail, call_args, ...)                                     \
  {                                                                             \
    uint64_t t0;                                                                \
    if (before(which, detail, &t0)) return CUDA_ERROR_NOT_PERMITTED;            \
    CUresult (*fn)(__VA_ARGS__) = (CUresult(*)(__VA_ARGS__))resolve(which);     \
    if (!fn) return 3; /* CUDA_ERROR_NOT_INITIALIZED */                         \
    CUresult rc = fn call_args;                                                 \
    after_call(which, t0, rc);                                                  \
    return rc;                                                                  \
  }

__attribute__((visibility("default"))) CUresult cuModuleLoad(void *module, const char *fname)
    WRAP(T_MODULE_LOAD, fname, (module, fname), void *, const char *)

__attribute__((visibility("default"))) CUresult cuModuleLoadData(void *module, const void *image)
    WRAP(T_MODULE_LOAD_DATA, NULL, (module, image), void *, const void *)

__attribute__((visibility("default"))) CUresult
cuModuleLoadDataEx(void *module, const void *image, unsigned int n, void *opts, void **vals)
    WRAP(T_MODULE_LOAD_DATA_EX, NULL, (module, image, n, opts, vals), void *, const void *,
         unsigned int, void *, void **)

__attribute__((visibility("default"))) CUresult cuModuleLoadFatBinary(void *module, const void *fat)
    WRAP(T_MODULE_LOAD_FAT_BINARY, NULL, (module, fat), void *, const void *)

__attribute__((visibility("default"))) CUresult
cuLibraryLoadData(void *lib, const void *code, void *jo, void **jv, unsigned int nj, void *lo,
                  void **lv, unsigned int nl)
    WRAP(T_LIBRARY_LOAD_DATA, NULL, (lib, code, jo, jv, nj, lo, lv, nl), void *, const void *,
         void *, void **, unsigned int, void *, void **, unsigned int)

__attribute__((visibility("default"))) CUresult
cuLibraryLoadFromFile(void *lib, const char *file, void *jo, void **jv, unsigned int nj,
                      void *lo, void **lv, unsigned int nl)
    WRAP(T_LIBRARY_LOAD_FROM_FILE, file, (lib, file, jo, jv, nj, lo, lv, nl), void *,
         const char *, void *, void **, unsigned int, void *, void **, unsigned int)

__attribute__((visibility("default"))) CUresult
cuLibraryGetKernel(void *kernel, void *library, const char *name)
    WRAP(T_LIBRARY_GET_KERNEL, name, (kernel, library, name), void *, void *, const char *)

#define PASS(which, call_args, ...)                                             \
  {                                                                             \
    CUresult (*fn)(__VA_ARGS__) = (CUresult(*)(__VA_ARGS__))resolve(which);     \
    if (!fn) return 3;                                                          \
    return fn call_args;                                                        \
  }

// Called again for kernels already loaded: logged (and failed) on first sight only.
__attribute__((visibility("default"))) CUresult cuKernelGetFunction(void *func, void *kernel) {
  if (!first_seen(T_KERNEL_GET_FUNCTION, kernel)) PASS(T_KERNEL_GET_FUNCTION, (func, kernel), void *, void *)
  const char *name = logging() ? handle_name("cuKernelGetName", kernel) : NULL;
  WRAP(T_KERNEL_GET_FUNCTION, name, (func, kernel), void *, void *)
}

__attribute__((visibility("default"))) CUresult
cuKernelSetAttribute(int attrib, int value, void *kernel, int dev) {
  if (!first_seen(T_KERNEL_SET_ATTRIBUTE, kernel))
    PASS(T_KERNEL_SET_ATTRIBUTE, (attrib, value, kernel, dev), int, int, void *, int)
  const char *name = logging() ? handle_name("cuKernelGetName", kernel) : NULL;
  WRAP(T_KERNEL_SET_ATTRIBUTE, name, (attrib, value, kernel, dev), int, int, void *, int)
}

__attribute__((visibility("default"))) CUresult
cuFuncSetAttribute(void *func, int attrib, int value) {
  if (!first_seen(T_FUNC_SET_ATTRIBUTE, func)) PASS(T_FUNC_SET_ATTRIBUTE, (func, attrib, value), void *, int, int)
  const char *name = logging() ? handle_name("cuFuncGetName", func) : NULL;
  WRAP(T_FUNC_SET_ATTRIBUTE, name, (func, attrib, value), void *, int, int)
}

// Hand back our wrapper for a tracked symbol, keeping the real one.
static void swap_in(const char *symbol, void **pfn) {
  int which = tracked(symbol);
  if (which < 0 || !pfn || !*pfn || *pfn == wrapper_fn[which]) return;
  atomic_store(&real_fn[which], *pfn);
  *pfn = wrapper_fn[which];
}

__attribute__((visibility("default"))) CUresult
cuGetProcAddress(const char *symbol, void **pfn, int version, unsigned long long flags) {
  CUresult (*fn)(const char *, void **, int, unsigned long long) =
      (CUresult(*)(const char *, void **, int, unsigned long long))resolve(T_GET_PROC_ADDRESS);
  if (!fn) return 3;
  CUresult rc = fn(symbol, pfn, version, flags);
  if (rc == 0) swap_in(symbol, pfn);
  return rc;
}

__attribute__((visibility("default"))) CUresult
cuGetProcAddress_v2(const char *symbol, void **pfn, int version, unsigned long long flags,
                    void *status) {
  CUresult (*fn)(const char *, void **, int, unsigned long long, void *) =
      (CUresult(*)(const char *, void **, int, unsigned long long, void *))resolve(
          T_GET_PROC_ADDRESS_V2);
  if (!fn) return 3;
  CUresult rc = fn(symbol, pfn, version, flags, status);
  if (rc == 0) swap_in(symbol, pfn);
  return rc;
}

__attribute__((constructor)) static void setup(void) {
  wrapper_fn[T_MODULE_LOAD] = (void *)cuModuleLoad;
  wrapper_fn[T_MODULE_LOAD_DATA] = (void *)cuModuleLoadData;
  wrapper_fn[T_MODULE_LOAD_DATA_EX] = (void *)cuModuleLoadDataEx;
  wrapper_fn[T_MODULE_LOAD_FAT_BINARY] = (void *)cuModuleLoadFatBinary;
  wrapper_fn[T_LIBRARY_LOAD_DATA] = (void *)cuLibraryLoadData;
  wrapper_fn[T_LIBRARY_LOAD_FROM_FILE] = (void *)cuLibraryLoadFromFile;
  wrapper_fn[T_LIBRARY_GET_KERNEL] = (void *)cuLibraryGetKernel;
  wrapper_fn[T_KERNEL_GET_FUNCTION] = (void *)cuKernelGetFunction;
  wrapper_fn[T_KERNEL_SET_ATTRIBUTE] = (void *)cuKernelSetAttribute;
  wrapper_fn[T_FUNC_SET_ATTRIBUTE] = (void *)cuFuncSetAttribute;
  wrapper_fn[T_GET_PROC_ADDRESS] = (void *)cuGetProcAddress;
  wrapper_fn[T_GET_PROC_ADDRESS_V2] = (void *)cuGetProcAddress_v2;
  ensure_init();
}

// --- dlsym ---------------------------------------------------------------------

static void *dlsym_tracked(void *handle, const char *name, int which) {
  void *fn = real_dlsym(handle, name);
  if (fn && fn != wrapper_fn[which]) {
    atomic_store(&real_fn[which], fn);
    fn = wrapper_fn[which];
  }
  return fn;
}

__attribute__((visibility("default"))) void *dlsym(void *handle, const char *name) {
  ensure_init();
  int which = tracked(name);
  if (which >= 0) return dlsym_tracked(handle, name, which);
  // A tail call: glibc's dlsym sees our caller's return address (RTLD_NEXT).
  return real_dlsym(handle, name);
}

// --- the Python side -----------------------------------------------------------

__attribute__((visibility("default"))) void sglang_cuda_load_shim_set_serving(int on) {
  ensure_init();
  atomic_store(&serving, on ? 1 : 0);
  emit("cuda_load_shim t=%llu pid=%d serving mark %d (loads so far %ld)",
       (unsigned long long)now_ns(), (int)getpid(), on ? 1 : 0, atomic_load(&count_before));
}

__attribute__((visibility("default"))) long sglang_cuda_load_shim_count(int after) {
  return atomic_load(after ? &count_after : &count_before);
}

__attribute__((visibility("default"))) void sglang_cuda_load_shim_note(const char *line) {
  ensure_init();
  emit("cuda_load_shim t=%llu tid=%ld note %s", (unsigned long long)now_ns(),
       (long)syscall(SYS_gettid), line);
}
