// Small test-only caller; production main always uses original fixed shapes.
#include <vector>
#include <cstdlib>
#include "../types.h"
#include "../capture.h"
int main(int argc,char**argv) {
  if(argc!=4)return 1;
  int m=std::atoi(argv[1]),n=std::atoi(argv[2]),p=std::atoi(argv[3]);
  if(m<1 || n<1 || p<1)return 1;
  std::vector<FP>a(size_t(m)*n,FP(1)/n),b(size_t(n)*p),cpu(size_t(m)*p,0),back(size_t(m)*p);
  std::srand(123);for(FP&x:b)x=std::rand()%256;
  for(int j=0;j<p;++j){FP sum=0;for(int k=0;k<n;++k)sum+=b[k*p+j];for(int k=0;k<n;++k)b[k*p+j]/=sum;}
  for(int r=0;r<3;++r)hellinger(a.data(),b.data(),back.data(),m,n,p);
  for(int i=0;i<m;++i)for(int k=0;k<n;++k)for(int j=0;j<p;++j)cpu[i*p+j]+=SQRT(a[i*n+k]*b[k*p+j]);
  bool ok=true;
  for(size_t q=0;q<cpu.size();++q){FP v=FP(1)-cpu[q];FP gate=!std::signbit(v);cpu[q]=SQRT(gate*v);if(!(FABS(cpu[q]-back[q])<1e-5))ok=false;}
  if(const char*dir=std::getenv("HELLINGER_CAPTURE_DIR")) {
    ok=save_array(dir,"a.bin",a.data(),a.size())&&ok;
    ok=save_array(dir,"b.bin",b.data(),b.size())&&ok;
    ok=save_array(dir,"c_host.bin",cpu.data(),cpu.size())&&ok;
    ok=save_array(dir,"c_back.bin",back.data(),back.size())&&ok;
  }
  std::printf("%s\n",ok?"PASS":"FAIL");return ok?0:1;
}
