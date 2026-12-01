// A stand-in libcuda.so.1 for the shim's CPU tests: the tracked entry points
// count their calls and succeed; cuGetProcAddress hands out its own functions.
#include <string.h>

static int calls;
int fake_cuda_calls(void) { return calls; }

int cuModuleLoadData(void **module, const void *image) {
  (void)image;
  calls++;
  if (module) *module = (void *)0x1;
  return 0;
}
int cuKernelGetFunction(void **func, void *kernel) {
  (void)kernel;
  calls++;
  if (func) *func = (void *)0x2;
  return 0;
}
int cuLibraryGetKernel(void **kernel, void *library, const char *name) {
  (void)library;
  (void)name;
  calls++;
  if (kernel) *kernel = (void *)0x3;
  return 0;
}
int cuKernelSetAttribute(int attrib, int value, void *kernel, int dev) {
  (void)attrib;
  (void)value;
  (void)kernel;
  (void)dev;
  calls++;
  return 0;
}
int cuFuncSetAttribute(void *func, int attrib, int value) {
  (void)func;
  (void)attrib;
  (void)value;
  calls++;
  return 0;
}
int cuKernelGetName(const char **name, void *kernel) {
  *name = kernel == (void *)0x3 ? "nvjet_sm100_fake" : "other_kernel";
  return 0;
}
int cuFuncGetName(const char **name, void *func) {
  (void)func;
  *name = "fake_function";
  return 0;
}
int cuMemAlloc(void **ptr, unsigned long size) {  // untracked
  (void)size;
  calls++;
  if (ptr) *ptr = (void *)0x4;
  return 0;
}
static void *lookup(const char *symbol) {
  if (strcmp(symbol, "cuModuleLoadData") == 0) return (void *)cuModuleLoadData;
  if (strcmp(symbol, "cuKernelGetFunction") == 0) return (void *)cuKernelGetFunction;
  if (strcmp(symbol, "cuLibraryGetKernel") == 0) return (void *)cuLibraryGetKernel;
  if (strcmp(symbol, "cuMemAlloc") == 0) return (void *)cuMemAlloc;
  return 0;
}
int cuGetProcAddress_v2(const char *symbol, void **pfn, int version, unsigned long long flags,
                        void *status) {
  (void)version;
  (void)flags;
  (void)status;
  *pfn = lookup(symbol);
  return *pfn ? 0 : 500;
}
