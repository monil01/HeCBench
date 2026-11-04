// Exact actual arrays, OUTSIDE native timer. No extra production calls.
#include "state_io.h"
#include "geometry.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <stdexcept>
void affine_dump(int iterations,const unsigned short*in,const unsigned short*out,const unsigned short*ref){
  const char*prefix=std::getenv("AFFINE_STATE_DUMP");if(!prefix)return;
  FILE*f=std::fopen((std::string(prefix)+".state").c_str(),"wb");if(!f)throw std::runtime_error("Cannot create actual Affine state");
  uint64_t h[6]={0x414646494e45ULL,X_SIZE,Y_SIZE,uint64_t(iterations),16,3};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1;
  for(const unsigned short*p:{in,out,ref})ok=ok&&std::fwrite(p,2,X_SIZE*Y_SIZE,f)==X_SIZE*Y_SIZE;
  int closed=std::fclose(f);if(!ok||closed)throw std::runtime_error("Affine state write failed");
}
