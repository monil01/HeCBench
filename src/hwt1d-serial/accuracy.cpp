#define main hwt_native_main
#include "main.cpp"
#undef main
#include "math_model.h"
static size_t checks=0;static long double worst=0;
static void require(bool yes,const char*name){++checks;if(!yes){fprintf(stderr,"FAIL %s check%zu\n",name,checks);exit(1);}}
int main(){
  for(unsigned requested:{1u,2u,3u,511u,512u,513u,65535u,65536u,65537u,8388607u,8388608u}){
    unsigned rounded=roundToPowerOf2(requested);require(rounded>=requested&&!(rounded&(rounded-1))&&(rounded==1||rounded/2<requested),"independent next-power coverage including16bitcarry");}
  for(unsigned power=0;power<=20;++power)for(int mode=0;mode<4;++mode){
    size_t n=size_t(1)<<power;std::vector<float>input(n),out(n,0),partial(n,0),host(n,0),gold,expectedpartial;
    for(size_t i=0;i<n;++i)input[i]=mode==0?1.f:mode==1?float(i==n/3):mode==2?float(int((i*17)%37)-18)/8.f:float(std::sin(i*.15));
    const auto initial=input;global_tree(input,gold,expectedpartial);
    for(int repeat=0;repeat<3;++repeat){require(runHaar(input.data(),out.data(),host.data(),partial.data(),n),"actual complete staged transform");require(input==initial,"original fullinput restored each physical repeat");
      for(size_t i=0;i<n;++i){require(out[i]==gold[i],"all coefficients exact globalFP32 tree nottilealgorithm");require(partial[i]==expectedpartial[i],"all persistent partial workspace includinguntouchedzeros");require(host[i]==out[i],"all host-stage merge fields exact");}}
    require(mathematical_haar(initial,out,checks,worst),"independent dyadic-prefix approximate+ideal Haar/inverse/energy");
  }
  float a[4]={},b[4]={},c[4]={};require(!haarStage(a,b,c,0,1,0)&&!haarStage(a,b,c,24,4,0)&&!haarStage(a,b,c,2,3,0)&&!haarStage(nullptr,b,c,1,2,0),"invalidinternalstage domains");
  printf("PASS %zu exactsource-globaltree/partial/inputrestore/closedform/idealHaar/inverse/energy checks maxscaled=%Lg\n",checks,worst);
}
