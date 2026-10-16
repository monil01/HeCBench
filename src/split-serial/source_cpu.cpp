/* Validation-only literal source scan4/warp/CTA/rank/bank-scatter phases.
 * Derived from NVIDIA original, same notice/EULA as main.cpp. No timed import. */
#include "split.h"
#include <cstring>
void split_source_stages(unsigned *keys)
{
  unsigned prefix[128],old[128],totals[128],warps[4],warp_prefix[4],scratch[512];
  for(unsigned shift=0;shift<4;++shift) {
    for(unsigned t=0;t<128;++t) {
      totals[t]=0;
      for(unsigned q=0;q<4;++q) totals[t]+=!((keys[4*t+q]>>shift)&1u);
      prefix[t]=totals[t];
    }
    for(unsigned offset=1;offset<32;offset*=2) {
      std::memcpy(old,prefix,sizeof(old));
      for(unsigned t=0;t<128;++t)
        if(t%32>=offset) prefix[t]=old[t]+old[t-offset];
    }
    for(unsigned w=0;w<4;++w) { warps[w]=prefix[w*32+31]; warp_prefix[w]=warps[w]; }
    for(unsigned offset=1;offset<4;offset*=2) {
      unsigned old_w[4]; std::memcpy(old_w,warp_prefix,sizeof(old_w));
      for(unsigned w=offset;w<4;++w) warp_prefix[w]=old_w[w]+old_w[w-offset];
    }
    unsigned total=warp_prefix[3];
    for(unsigned t=0;t<128;++t) {
      unsigned address=prefix[t]-totals[t]+(t/32?warp_prefix[t/32-1]:0);
      for(unsigned q=0;q<4;++q) {
        unsigned index=4*t+q,key=keys[index],pred=!((key>>shift)&1u);
        unsigned rank=pred?address:total+index-address;
        scratch[(rank&3)*128+(rank>>2)]=key;
        address+=pred;
      }
    }
    for(unsigned t=0;t<128;++t)
      for(unsigned q=0;q<4;++q) keys[4*t+q]=scratch[t+q*128];
  }
}
