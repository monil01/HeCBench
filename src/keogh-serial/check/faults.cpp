#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" void *__real_malloc(size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void *__wrap_malloc(size_t n) {
  static unsigned count=0; ++count; const char *mode=getenv("KEOGH_TEST_FAIL");
  if(mode && strncmp(mode,"malloc",6)==0 && count==strtoul(mode+6,nullptr,10)) return nullptr;
  return __real_malloc(n);
}
extern "C" size_t __wrap_fwrite(const void *p,size_t s,size_t n,FILE *f) {
  const char *mode=getenv("KEOGH_TEST_FAIL");
  return mode && strcmp(mode,"write")==0 ? 0 : __real_fwrite(p,s,n,f);
}
extern "C" int __wrap_fclose(FILE *f) {
  int result=__real_fclose(f); const char *mode=getenv("KEOGH_TEST_FAIL");
  return mode && strcmp(mode,"close")==0 ? EOF : result;
}
