#include "kernel.h"
#include "reference.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
static unsigned long long checks=0,failures=0,geometry_cases=0;
static void need(bool ok,const char* why){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s at%llu\n",why,checks);}

// Independent integer->IEEE bit construction; does not reuse source FP casts.
static std::uint32_t float_integer_bits(std::uint32_t value){
  if(!value)return 0;
  int bits=0;for(std::uint32_t v=value;v;v>>=1)++bits;
  std::uint64_t significand;
  if(bits<=24)significand=std::uint64_t(value)<<(24-bits);
  else{
    int shift=bits-24;significand=value>>shift;
    std::uint64_t rest=value-(significand<<shift),half=1ULL<<(shift-1);
    if(rest>half||(rest==half&&(significand&1)))++significand;
    if(significand==(1ULL<<24)){significand>>=1;++bits;}
  }
  return std::uint32_t(bits+126)<<23 | std::uint32_t(significand&0x7fffff);
}
static std::uint64_t double_integer_bits(std::uint32_t value){
  if(!value)return 0;
  int bits=0;for(std::uint32_t v=value;v;v>>=1)++bits;
  return std::uint64_t(bits+1022)<<52 | ((std::uint64_t(value)<<(53-bits))&0xfffffffffffffULL);
}
static void one_geometry(const int64_t* shape,const int64_t* stride,const int64_t* dims,int count){
  ++geometry_cases;
  int64_t contiguous[3]={shape[1]*shape[2],shape[2],1};
  int64_t n=shape[0]*shape[1]*shape[2],capacity=1;
  for(int j=0;j<3;++j)capacity+=(shape[j]-1)*stride[j];
  std::vector<float> input(capacity+2),out(n+2,-9),source(n+2,-9),again(n+2,-9);
  std::vector<double> din(capacity+2),dout(n+2,-9),dsource(n+2,-9),dagain(n+2,-9);
  for(int64_t j=0;j<capacity+2;++j){input[j]=float(j*3+7);din[j]=double(j*3+7);}
  std::vector<float> original=input;std::vector<double> doriginal=din;
  flip_kernel<float>(input.data()+1,out.data()+1,n,dims,count,stride,contiguous,shape,3);
  flip_kernel<double>(din.data()+1,dout.data()+1,n,dims,count,stride,contiguous,shape,3);
  flip_kernel_cpu<float>(input.data()+1,source.data()+1,n,dims,count,stride,contiguous,shape,3);
  flip_kernel_cpu<double>(din.data()+1,dsource.data()+1,n,dims,count,stride,contiguous,shape,3);
  need(out==source&&dout==dsource,"every controlled field literal original CPU");
  bool mirror[3]={};for(int j=0;j<count;++j)if(dims[j]>=0&&dims[j]<3)mirror[dims[j]]=!mirror[dims[j]];
  std::vector<int> visits(capacity,0);
  // Independent nested-coordinate enumeration, not kernel quotient traversal.
  for(int64_t a=0;a<shape[0];++a)for(int64_t b=0;b<shape[1];++b)for(int64_t c=0;c<shape[2];++c){
    int64_t target=(a*shape[1]+b)*shape[2]+c;
    int64_t src=(mirror[0]?shape[0]-1-a:a)*stride[0]+(mirror[1]?shape[1]-1-b:b)*stride[1]+(mirror[2]?shape[2]-1-c:c)*stride[2];
    need(src>=0&&src<capacity,"mathematical view address bounds");++visits[src];
    need(out[target+1]==input[src+1]&&dout[target+1]==din[src+1],"independent mixed-coordinate permutation");
  }
  int64_t visited=0;for(int v:visits){need(v<=1,"bijection no duplicate view address");visited+=v;}
  need(visited==n,"all view addresses visited exactly once");
  need(out.front()==-9&&out.back()==-9&&dout.front()==-9&&dout.back()==-9,"output boundary canaries");
  need(input==original&&din==doriginal,"all input storage immutable");
  if(stride[0]==contiguous[0]&&stride[1]==contiguous[1]&&stride[2]==1){
    flip_kernel<float>(out.data()+1,again.data()+1,n,dims,count,stride,contiguous,shape,3);
    flip_kernel<double>(dout.data()+1,dagain.data()+1,n,dims,count,stride,contiguous,shape,3);
    need(std::memcmp(again.data()+1,input.data()+1,n*sizeof(float))==0&&
         std::memcmp(dagain.data()+1,din.data()+1,n*sizeof(double))==0,"flip involution");
  }
}
static void fixtures(){
  static_assert(std::numeric_limits<float>::is_iec559&&sizeof(float)==4&&sizeof(double)==8,"IEEE binary32/64 source contract");
  for(int64_t a:{1,2,3,5})for(int64_t b:{1,2,4})for(int64_t c:{1,2,3,7}){
    int64_t shape[3]={a,b,c};
    for(int view=0;view<3;++view){
      int64_t stride[3];
      if(view==0){stride[0]=b*c;stride[1]=c;stride[2]=1;}
      if(view==1){stride[0]=b*(c+1)+2;stride[1]=c+1;stride[2]=1;}
      if(view==2){stride[0]=1;stride[1]=a;stride[2]=a*b;}
      for(int mask=0;mask<8;++mask){int64_t dims[3];int count=0;for(int j=0;j<3;++j)if(mask&(1<<j))dims[count++]=j;one_geometry(shape,stride,dims,count);}
      int64_t duplicates[5]={0,0,2,1,1};one_geometry(shape,stride,duplicates,5);
      int64_t ignored[3]={-1,1,3};one_geometry(shape,stride,ignored,3);
    }
  }
  int64_t shape[3]={2,2,2},stride[3]={4,2,1};float x=1,y=-9;
  flip_kernel<float>(&x,&y,0,nullptr,0,stride,stride,shape,3);need(y==-9,"zero-size API no writes");
  std::vector<std::uint32_t> values;
  for(std::uint32_t v=0;v<65536;++v)values.push_back(v);
  for(int bit=24;bit<=31;++bit)for(int offset=-257;offset<=257;++offset){
    std::uint64_t v=(1ULL<<bit)+offset;if(v<=0xffffffffULL)values.push_back(v);
  }
  values.push_back(2146688999U);values.push_back(1073741823U);values.push_back(0xffffffffU);
  for(std::uint32_t v:values){float f=float(v);double d=double(v);std::uint32_t fb;std::uint64_t db;
    std::memcpy(&fb,&f,4);std::memcpy(&db,&d,8);
    need(fb==float_integer_bits(v),"independent IEEE nearest-even integer-to-float bits");
    need(db==double_integer_bits(v),"independent exact integer-to-double bits");
  }
  need(float_integer_bits(16777217)==0x4b800000&&float_integer_bits(16777219)==0x4b800002,"known FP32 tie-to-even plateaus");
  std::printf("fixtures geometries=%llu rounding_values=%zu source/math/involution/views/duplicateaxes\n",geometry_cases,values.size());
}
static void read(FILE* f,void* out,std::size_t bytes){if(std::fread(out,1,bytes,f)!=bytes){std::fprintf(stderr,"Truncated flip capture\n");std::exit(2);}}
static std::uint32_t expected_index(std::uint32_t index,std::uint32_t side,unsigned flips){
  // Mathematical row-major Cartesian decoding from least significant axis.
  std::uint32_t c=index%side;index/=side;std::uint32_t b=index%side,a=index/side;
  if(flips>0)a=side-1-a;
  if(flips>1)b=side-1-b;
  if(flips>2)c=side-1-c;
  return (a*side+b)*side+c;
}
static int actual(const char* dir,unsigned side,unsigned repeats,unsigned flips){
  if(!side||side>1290||!repeats||flips>3)return 2;
  std::uint64_t n=std::uint64_t(side)*side*side;
  const int chunk=65536;
  std::vector<std::uint32_t> floats(chunk);std::vector<std::uint64_t> doubles(chunk);
  for(unsigned width:{4U,8U})for(unsigned phase:{0U,1U}){
    char path[4096];int len=std::snprintf(path,sizeof(path),"%s/w%u-p%u.bin",dir,width,phase);
    if(len<0||std::size_t(len)>=sizeof(path))return 2;
    FILE* f=std::fopen(path,"rb");if(!f){std::perror(path);return 2;}
    std::uint32_t h[10],want[10]={0x464c5031,1,width,3,side,flips,repeats,phase,(unsigned)n,(unsigned)(n>>32)};
    read(f,h,sizeof h);need(std::memcmp(h,want,sizeof h)==0,"exact actual header/native contract");
    for(std::uint64_t offset=0;offset<n;){
      unsigned count=unsigned(std::min<std::uint64_t>(chunk,n-offset));
      if(width==4)read(f,floats.data(),count*4);else read(f,doubles.data(),count*8);
      for(unsigned j=0;j<count;++j){
        std::uint32_t index=offset+j,source=phase?expected_index(index,side,flips):index;
        if(phase&&flips==3)need(source==n-1-index,"ALL mathematical default reversal identities");
        if(width==4)need(floats[j]==float_integer_bits(source),"ALL actual FP32 input/final permutation and cast bits");
        else need(doubles[j]==double_integer_bits(source),"ALL actual FP64 input/final permutation bits");
      }
      offset+=count;
    }
    need(std::fgetc(f)==EOF&&!std::ferror(f),"exact capture length/readstatus");need(std::fclose(f)==0,"capture close");
    std::printf("actual width%u phase%u fields=%llu exactcoordinate/IEEEbits\n",width,phase,(unsigned long long)n);
  }
  return 0;
}
int main(int argc,char** argv){
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  if(argc==1)fixtures();
  else if(argc==6&&std::strcmp(argv[1],"--check-dir")==0){if(actual(argv[2],std::atoi(argv[3]),std::atoi(argv[4]),std::atoi(argv[5])))return 2;}
  else return 2;
  std::printf("%s checks=%llu failures=%llu\n",failures?"FAIL":"PASS",checks,failures);return failures?1:0;
}
