#include "conv.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
static size_t checks=0;static long double worst=0;
static void require(bool ok,const char*name){++checks;if(!ok){fprintf(stderr,"FAIL %s check%zu\n",name,checks);exit(1);}}
static void near(float a,long double b,const char*name){long double e=fabsl(a-b)/std::max(1.L,fabsl(b));worst=std::max(worst,e);require(std::isfinite(a)&&std::isfinite(b)&&e<=1.e-3L,name);}
static void fixture(int w,int h,int pad,int mode){int pitch=w+pad;size_t size=size_t(pitch)*h;
  std::vector<float>input(size,-99),row(size,-71),out(size,-73);float k[17];
  for(int j=0;j<17;++j)k[j]=mode==0?(j==8?1.f:0.f):mode==1?1.f:mode==2?float(j+1):float(j%5-2)/8.f;
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)input[size_t(y)*pitch+x]=mode==0?float((x*17+y*13)%43-21)/16.f:mode==1?1.f:mode==2?float(x==31&&y==17):float(std::sin((x+1)*.12+(y+1)*.37));
  for(int repeat=0;repeat<3;++repeat){
    std::fill(row.begin(),row.end(),-71);std::fill(out.begin(),out.end(),-73);
    convolutionRows(row.data(),input.data(),k,w,h,pitch);convolutionColumns(out.data(),row.data(),k,w,h,pitch);
    for(int y=0;y<h;++y)for(int x=0;x<pitch;++x){size_t at=size_t(y)*pitch+x;
      if(x>=w){require(row[at]==-71&&out[at]==-73,"pitched output padding untouched");continue;}
      float exact=0;long double ideal=0;
      for(int dx=-8;dx<=8;++dx)if(x+dx>=0&&x+dx<w){exact+=k[8-dx]*input[size_t(y)*pitch+x+dx];ideal+=(long double)k[8-dx]*input[size_t(y)*pitch+x+dx];}
      require(row[at]==exact,"all row outputs source-order FP32 direct check");near(row[at],ideal,"independent long-double row math");
      float v=0;for(int dy=-8;dy<=8;++dy)if(y+dy>=0&&y+dy<h)v+=k[8-dy]*row[size_t(y+dy)*pitch+x];
      require(out[at]==v,"all column outputs source-order FP32 direct check");
      if(mode==0)require(out[at]==input[at],"known identity kernel all pixels");
      else if(mode==1){int nx=std::min(w-1,x+8)-std::max(0,x-8)+1,ny=std::min(h-1,y+8)-std::max(0,y-8)+1;require(out[at]==nx*ny,"constant kernel analytic halo support");}
      else if(mode==2){float expected=(std::abs(x-31)<=8&&std::abs(y-17)<=8)?k[8+x-31]*k[8+y-17]:0;require(out[at]==expected,"asymmetric impulse exact outer product and kernel reversal");}
      else if(repeat==0){long double mathematical=0;
        // Independent direct 2D outer-product sum; no production intermediates.
        for(int dy=-8;dy<=8;++dy)for(int dx=-8;dx<=8;++dx)if(y+dy>=0&&y+dy<h&&x+dx>=0&&x+dx<w)
          mathematical+=(long double)input[size_t(y+dy)*pitch+x+dx]*k[8-dy]*k[8-dx];
        near(out[at],mathematical,"independent complete 2D convolution");}
    }
  }
}
int main(){for(int mode=0;mode<4;++mode)for(int side:{1,2,3})fixture(128*side,64*side,side==2?0:side*3,mode);
  printf("PASS %zu convolution source-order/independent2D/identity/constant/impulse/pitch/repeat checks maxscaled=%Lg\n",checks,worst);
}
