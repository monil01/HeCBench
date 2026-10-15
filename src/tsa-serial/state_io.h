#ifndef TSA_STATE_IO_H
#define TSA_STATE_IO_H
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#include <string>

// Optional diagnostics after timing, never used as production input/cache.
static inline bool write_state(unsigned size, int width, int height, int repeat,
                        const void *a, const void *b,
                        const void *real, const void *imag,
                        const void *ref_real, const void *ref_imag) {
  const char *directory=getenv("TSA_STATE_DIR");
  if (!directory) return true;
  std::string path=std::string(directory)+(size==4 ? "/float.state" : "/double.state");
  FILE *file=fopen(path.c_str(),"wb");
  if (!file) { perror(path.c_str()); return false; }
  uint32_t header[4]={(uint32_t)width,(uint32_t)height,(uint32_t)repeat,size};
  size_t bytes=(size_t)width*height*size;
  bool ok=fwrite("TSASTA1\0",1,8,file)==8 && fwrite(header,sizeof(header),1,file)==1 &&
      fwrite(a,size,1,file)==1 && fwrite(b,size,1,file)==1 &&
      fwrite(real,1,bytes,file)==bytes && fwrite(imag,1,bytes,file)==bytes &&
      fwrite(ref_real,1,bytes,file)==bytes && fwrite(ref_imag,1,bytes,file)==bytes;
  if (fclose(file)) ok=false;
  if (!ok) fprintf(stderr,"State output failed\n");
  return ok;
}
#endif
