#include "axpby.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <limits>
static unsigned long long checks=0;
static void need(bool ok,const char *why){++checks;if(!ok){std::fprintf(stderr,"FAIL %s checks=%llu\n",why,checks);std::exit(2);}}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
static uint32_t integer_bits(uint32_t n){if(!n)return 0;unsigned e=0;for(uint32_t t=n;t>>1;t>>=1)++e;need(e<=23,"exact binary32 integer domain");return ((e+127)<<23)|((n<<(23-e))&0x7fffff);}
struct Rng{uint32_t state[31];int front=3,rear=0;explicit Rng(uint32_t seed){state[0]=seed;for(int i=1;i<31;i++)state[i]=16807ull*state[i-1]%2147483647;for(int i=0;i<310;i++)next();}uint32_t next(){uint32_t v=state[front]+state[rear];state[front]=v;if(++front==31)front=0;if(++rear==31)rear=0;return v>>1;}};
// Numerical-independent source work-count model, using chunk sizes/addresses
// only, not production metadata, outputs or coefficients.
static Work counts(const Tensor *t,int n,int chunk){
  Work w{};uint64_t occupied=0,entries=0;
  for(int k=0;k<n;k++){
    ++entries;uint64_t nc=(t[k].length+chunk-1)/chunk;
    for(uint64_t j=0;j<nc;j++){
      uint64_t take=std::min<uint64_t>(chunk,uint64_t(t[k].length)-j*chunk);
      ++w.blocks;w.lanes+=512;w.valid+=take;
      bool aligned=((reinterpret_cast<uintptr_t>(t[k].x)|reinterpret_cast<uintptr_t>(t[k].y)|reinterpret_cast<uintptr_t>(t[k].out))&15)==0;
      uint64_t packets=(aligned&&t[k].length%4==0&&chunk%4==0)?take/4:((take+2047)/2048)*512;
      w.packets+=packets;w.arithmetic+=4*packets;++occupied;
      if(occupied==320||(entries==48&&j+1==nc)||(k+1==n&&j+1==nc)){++w.launches;occupied=0;entries=j+1==nc?0:1;}
    }
  }
  return w;
}
static void read(FILE *f,void *p,size_t n){need(std::fread(p,1,n,f)==n,"complete capture");}
static void artifact(const char *path,bool standard){
  FILE *f=std::fopen(path,"rb");need(f!=nullptr,"capture open");uint64_t magic;uint32_t n;
  read(f,&magic,8);read(f,&n,4);need(magic==0x4158504259413031ULL&&n<=100000,"header");if(standard)need(n==1000,"original1000tensors");
  std::vector<std::vector<float>> x(n),y(n),out(n);std::vector<Tensor> t(n);Rng rng(123);uint64_t total=0;
  for(uint32_t k=0;k<n;k++){
    uint64_t length;uint32_t align;read(f,&length,8);read(f,&align,4);
    need(length==rng.next()%(1024*1024)+1024,"everyactual tensor length/source independentRNG");need(align==0,"allactual sourceCUDA/defaulthost16bytealigned packet domain");
    total+=length;x[k].resize(length);y[k].resize(length);out[k].resize(length);
    read(f,x[k].data(),length*4);read(f,y[k].data(),length*4);
    for(uint64_t i=0;i<length;i++)need(bits(x[k][i])==integer_bits(rng.next()%length),"ALLactual x source RNG allxfirst");
    for(uint64_t i=0;i<length;i++)need(bits(y[k][i])==integer_bits(rng.next()%length),"ALLactual y source RNG allysecond");
    t[k]={x[k].data(),y[k].data(),out[k].data(),int64_t(length)};
  }
  std::vector<float> cpu;
  for(uint32_t k=0;k<n;k++){
    read(f,out[k].data(),out[k].size()*4);cpu.resize(out[k].size());float *p=cpu.data();axpby_source(t.data()+k,1,1,1,&p);
    for(size_t i=0;i<out[k].size();i++){
      need(bits(out[k][i])==bits(cpu[i]),"ALLactual original host reference bits");
      uint32_t sum=uint32_t(x[k][i])+uint32_t(y[k][i]);need(bits(out[k][i])==integer_bits(sum),"ALLactual independent wide integer x+y exactbits");
    }
  }
  for(int chunk=256;chunk<=1024*1024;chunk*=2){
    Work actual;uint32_t fields[3];read(f,&actual,48);read(f,fields,12);
    Work expected=counts(t.data(),int(n),chunk);
    need(fields[0]==unsigned(chunk)&&fields[1]==0&&fields[2]==1,"all13actual native/finite/case receipts");
    need(!std::memcmp(&actual,&expected,48),"all13actual metadata flush/carry/block/lane/guarded-ILP work counts");
    need(actual.valid==total,"everyactual tensor word physicallywritten EACHcase");
  }
  need(std::fgetc(f)==EOF&&!std::ferror(f),"complete EOF");need(!std::fclose(f),"close");
  std::printf("PASS allactual tensor inputs/sourceCPU/independentinteger sum/RNG/all13work receipts tensors=%u words=%llu checks=%llu\n",n,(unsigned long long)total,checks);
}
static void test_set(const std::vector<int> &lengths,int offset){
  int n=lengths.size();std::vector<std::vector<float>> x(n),y(n),out(n),cpu(n);std::vector<Tensor> tensors(n);std::vector<float *> gold(n);
  for(int k=0;k<n;k++){
    int length=lengths[k];x[k].resize(length+offset);y[k].resize(length+offset);out[k].resize(length+offset+1);cpu[k].resize(length);gold[k]=cpu[k].data();
    for(int i=0;i<length;i++){x[k][i+offset]=float((i*37+k*13)%127-63)*.25f;y[k][i+offset]=float((i*11+k*17)%111-55)*.5f;}
    tensors[k]={x[k].data()+offset,y[k].data()+offset,out[k].data()+offset,length};
  }
  for(int chunk:{256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576}){
    for(auto &o:out)std::fill(o.begin(),o.end(),-99999);
    int noop=0;Work actual=axpby_kernel(tensors.data(),n,chunk,-.5f,2.f,-1,noop),expected=counts(tensors.data(),n,chunk);
    need(!std::memcmp(&actual,&expected,48)&&noop==0,"fixture complete sourcework andfiniteflag");
    axpby_source(tensors.data(),n,-.5f,2.f,gold.data());
    for(int k=0;k<n;k++){
      need(out[k].back()==-99999&&(!offset||out[k].front()==-99999),"guarded packet/metadata tensor boundaries");
      for(int i=0;i<lengths[k];i++){
        int ix=(i*37+k*13)%127-63,iy=(i*11+k*17)%111-55;
        float math=float(-ix+8*iy)/8;
        need(bits(tensors[k].out[i])==bits(cpu[k][i]),"EVERYfixture source CPU bits");need(bits(tensors[k].out[i])==bits(math),"EVERYfixture exact dyadic affine math");
      }
    }
  }
}
static void fixtures(){
  Rng rng(123);std::srand(123);for(int i=0;i<100000;i++)need(rng.next()==unsigned(std::rand()),"independent RNG reference");
  std::vector<int> sizes={1,2,3,4,255,256,257,511,512,513,1023,1024,1025,2047,2048,2049,8193,256*321+3,1024*321};
  test_set(sizes,0);test_set(sizes,1);test_set({},0);
  for(int n:{47,48,49,320,321,1000}){std::vector<int> lengths(n);for(int i=0;i<n;i++)lengths[i]=i%3==0?4:i%3==1?257:513;test_set(lengths,0);}
  float x[4]={1,std::numeric_limits<float>::infinity(),3,4},y[4]={1,2,std::numeric_limits<float>::quiet_NaN(),4},out[4];Tensor t{x,y,out,4};
  for(int arg:{-1,0,1,2}){int flag=0;axpby_kernel(&t,1,256,1,1,arg,flag);need(flag==(arg==2?0:1),"sourcefiniteargumentmasks");}
  for(float &v:x)v=1;
  for(float &v:y)v=2;
  int sticky=1;axpby_kernel(&t,1,256,1,1,-1,sticky);need(sticky==1,"sticky diagnostic does not gate computation");
  for(float v:out)need(v==3,"flag doesnot skip affine operation");
  std::printf("PASS sourceCPU/independentdyadic/metadata48-320/512laneILP4/aligned-tail/finite/RNG fixtures checks=%llu\n",checks);
}
int main(int argc,char **argv){if(argc==1){fixtures();return 0;}if(argc==2){artifact(argv[1],false);return 0;}if(argc==3&&!std::strcmp(argv[1],"--standard")){artifact(argv[2],true);return 0;}return 2;}
