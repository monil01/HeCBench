#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" void *__real_malloc(size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void *__wrap_malloc(size_t n) {
  static int calls=0; ++calls;
  const char *s=getenv("ALIGNED_TEST_FAIL");
  if(s && ((strcmp(s,"malloc1")==0 && calls==1) || (strcmp(s,"malloc2")==0 && calls==2))) return nullptr;
  return __real_malloc(n);
}
extern "C" size_t __wrap_fwrite(const void *p,size_t s,size_t n,FILE *f) {
  const char *mode=getenv("ALIGNED_TEST_FAIL");
  if(mode && strcmp(mode,"write")==0) return 0;
  return __real_fwrite(p,s,n,f);
}
extern "C" int __wrap_fclose(FILE *f) {
  int status=__real_fclose(f);
  const char *mode=getenv("ALIGNED_TEST_FAIL");
  return mode && strcmp(mode,"close")==0 ? EOF : status;
}
