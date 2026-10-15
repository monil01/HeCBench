#include "rotate.hpp"
#include <cstring>
#include <cfloat>
#include <vector>
#include <stdexcept>
// Independent IEEE754 integer-to-binary32 nearest-even encoder. No float cast
// or production permutation is reused to validate original index plateaus.
uint32_t source_index_bits(uint32_t v){
  if(!v)return 0;
  unsigned exponent=0;uint32_t t=v;
  if(t>=65536){t>>=16;exponent+=16;}
  if(t>=256){t>>=8;exponent+=8;}
  if(t>=16){t>>=4;exponent+=4;}
  if(t>=4){t>>=2;exponent+=2;}
  if(t>=2)++exponent;
  uint32_t significand;
  if(exponent<=23)significand=v<<(23-exponent);
  else{unsigned shift=exponent-23;significand=v>>shift;uint32_t rest=v&((1u<<shift)-1),half=1u<<(shift-1);if(rest>half||(rest==half&&(significand&1)))++significand;if(significand==16777216){significand>>=1;++exponent;}}
  return ((exponent+127)<<23)|(significand&0x7fffff);
}
static uint32_t bits(const float* p){uint32_t b;memcpy(&b,p,4);return b;}
void validate_initial(const float* matrix,int n){
  if(sizeof(float)!=4||FLT_RADIX!=2||FLT_MANT_DIG!=24)throw std::runtime_error("binary32 source host required");
  size_t count=size_t(n)*n;
  for(size_t i=0;i<count;++i)if(bits(matrix+i)!=source_index_bits(uint32_t(i)))throw std::runtime_error("actual input differs independent source FP32 index rounding");
}
// Inverse coordinate map derived from clockwise geometric rotation, NOT the
// ring-cycle implementation. Mod4 is oracle mathematics ONLY; both actual
// algorithms execute every rotation. No permutation-index table exists.
static size_t original_index(int n,int row,int col,unsigned step){
  switch(step%4){case 1:return size_t(n-1-col)*n+row;case 2:return size_t(n-1-row)*n+n-1-col;case 3:return size_t(col)*n+n-1-row;default:return size_t(row)*n+col;}
}
void validate_coordinates(const float* actual,const float* initial,int n,unsigned step){
  for(int r=0;r<n;++r)for(int c=0;c<n;++c)if(bits(actual+size_t(r)*n+c)!=bits(initial+original_index(n,r,c,step)))throw std::runtime_error("EVERY actual cell fails independent clockwise coordinate/bit oracle");
}
void validate_bijection(int n){
  size_t count=size_t(n)*n;std::vector<unsigned char> seen(count,0);
  for(int r=0;r<n;++r)for(int c=0;c<n;++c){size_t k=original_index(n,r,c,1);if(k>=count||seen[k]++)throw std::runtime_error("coordinate map not a bijection");size_t rr=k/n,cc=k%n;size_t inverse=cc*size_t(n)+n-1-rr;if(inverse!=size_t(r)*n+c)throw std::runtime_error("rotation inverse coordinate identity failed");}
  for(auto v:seen)if(v!=1)throw std::runtime_error("coordinate permutation misses position");
}
bool native_equal(const float* a,const float* b,size_t n){for(size_t i=0;i<n;++i)if(a[i]!=b[i])return false;return true;}
