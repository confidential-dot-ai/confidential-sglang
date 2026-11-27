// Another LD_PRELOAD library after the shim, interposing getppid the usual way:
// dlsym(RTLD_NEXT) must find libc's, which works only if the shim's dlsym keeps
// this library as the caller (a tail call). Otherwise it finds itself again.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>

pid_t getppid(void) {
  static int depth;
  if (++depth > 3) {
    fprintf(stderr, "other_preload: getppid found itself through RTLD_NEXT\n");
    _exit(3);
  }
  pid_t (*next)(void) = (pid_t(*)(void))dlsym(RTLD_NEXT, "getppid");
  pid_t pid = next ? next() : -1;
  depth--;
  return pid;
}
