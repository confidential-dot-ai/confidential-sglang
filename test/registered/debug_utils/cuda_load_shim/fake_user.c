// Like Triton's launcher module: linked against libcuda, dlopen'd RTLD_LOCAL,
// calling the driver directly.
int cuModuleLoadData(void **module, const void *image);
int fake_user_load(void) {
  void *module = 0;
  return cuModuleLoadData(&module, "image");
}
