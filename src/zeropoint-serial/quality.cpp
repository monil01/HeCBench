// Explicit source-quality receipts outside the generated standard's domain.
#include "functions.h"
#include "math_oracle.h"
#include <cstdio>
#include <initializer_list>
int main(){
 float tiny=std::numeric_limits<float>::denorm_min(),huge=std::numeric_limits<float>::max();
 float lo[]={tiny,-tiny,-huge},hi[]={tiny,tiny,huge};
 for(bool sparse:{false,true})for(int range=0;range<3;++range){
 int qlo=range==0?-127:range==1?-128:0,qhi=range==2?255:127;
 float scale[3];int32_t zp[3];zero_point(lo,hi,qlo,qhi,3,sparse,scale,zp);
 for(int i=0;i<3;++i){Math m=mathematical(lo[i],hi[i],qlo,qhi,sparse);
 if(!std::isfinite(scale[i])||zp[i]!=m.real_zp)
 std::printf("source-limit lo=%a hi=%a sparse=%d q=[%d,%d] scale=%a zp=%d real_scale=%.18Lg real_zp=%d\n",double(lo[i]),double(hi[i]),sparse,qlo,qhi,double(scale[i]),zp[i],m.real_scale,m.real_zp);
 }
 }
}
