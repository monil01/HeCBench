// Independent whole-capture integer-prefix math + RNG and literal source CPU.
// No production kernel TU is linked into this validator.
#include "source_cpu.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

struct Field {
    const unsigned char* bytes;
    size_t length;
    Field(const std::string& path,size_t expected):bytes(nullptr),length(expected) {
        int fd=open(path.c_str(),O_RDONLY);
        if(fd<0)throw std::runtime_error("missing "+path);
        struct stat info;
        if(fstat(fd,&info)||size_t(info.st_size)!=length){close(fd);throw std::runtime_error("wrong whole field size "+path);}
        void* mapping=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        if(mapping==MAP_FAILED)throw std::runtime_error("cannot map "+path);
        bytes=static_cast<const unsigned char*>(mapping);
    }
    ~Field(){if(bytes)munmap(const_cast<unsigned char*>(bytes),length);}
    Field(const Field&)=delete;
    Field& operator=(const Field&)=delete;
    uint16_t u16(size_t i)const{return uint16_t(bytes[2*i])|(uint16_t(bytes[2*i+1])<<8);}
};
struct GlibcRand {
    uint32_t state[31];int front=3,rear=0;
    explicit GlibcRand(uint32_t seed) {
        int64_t s=seed?seed:1;state[0]=uint32_t(s);
        for(int i=1;i<31;++i){s=s*16807%2147483647;state[i]=uint32_t(s);}
        for(int i=0;i<310;++i)next();
    }
    uint32_t next(){uint32_t sum=state[front]+state[rear];state[front]=sum;
        front=(front+1)%31;rear=(rear+1)%31;return sum>>1;}
};
static unsigned long long checks=0,failures=0;
static void require(bool good,const char* label,size_t i=0) {
    ++checks;if(!good&&++failures<=10)std::fprintf(stderr,"FAIL %s at=%zu\n",label,i);
}
int main(int argc,char**argv) {
  try {
    if(argc!=3)throw std::runtime_error("check EVIDENCE_PATH INPUT_WIDTH");
    size_t N=std::stoull(argv[2]);
    std::string root=argv[1],dir=root+"/n"+std::to_string(N);
    Field input(dir+"/input.u8",N),mask(root+"/n10/mask.u8",10);
    for(int j=0;j<10;++j)require(mask.bytes[j]==1,"ALL actual mask slots are one",j);
    GlibcRand independent(123);std::srand(123);
    for(size_t i=0;i<N;++i) {
        uint32_t word=independent.next();
        require(word==uint32_t(std::rand()),"independent additive RNG vs literal source replay",i);
        require(input.bytes[i]==word%256,"ALL observed RNG inputs",i);
    }
    for(int width:{3,5,7,9}) {
        Field out(dir+"/output-m"+std::to_string(width)+".u16le",2*N);
        int radius=width/2;
        // Exact sliding PREFIX DIFFERENCE, not the source tap loop. This is
        // checker-only; production executes all original multiplies and loads.
        uint64_t sum=0;
        for(int k=0;k<=radius&&size_t(k)<N;++k)sum+=input.bytes[k];
        uint64_t output_mass=0,weighted_input_mass=0;
        for(size_t i=0;i<N;++i) {
            uint16_t actual=out.u16(i);
            require(actual==sum,"exact independent zero-padded convolution",i);
            require(actual<=unsigned(width*255),"INT16/FP32 exact-safe range",i);
            output_mass+=actual;
            size_t left=i>size_t(radius)?i-radius:0,right=std::min(N,i+radius+1);
            weighted_input_mass+=uint64_t(input.bytes[i])*(right-left);
            if(i>=size_t(radius))sum-=input.bytes[i-radius];
            if(i+radius+1<N)sum+=input.bytes[i+radius+1];
        }
        require(output_mass==weighted_input_mass,"whole boundary-weighted mass identity");
        std::printf("INTEGER EXACT width=%d N=%zu all outputs checked mass=%llu\n",width,N,(unsigned long long)output_mass);
    }
    // Literal ORIGINAL source CPU helper: reconstruct only from observed lossless
    // files, not RNG/expected regeneration. Every source-domain sum is an exact
    // integer <=2295 in each type, so native abs1e-3 implies exact result here.
    // Producer already compared every typed raw byte across ALL180 variants.
    {
        std::vector<double>a(N),b(N);double m[10];
        for(size_t i=0;i<N;++i)a[i]=input.bytes[i];for(int j=0;j<10;++j)m[j]=mask.bytes[j];
        for(int width:{3,5,7,9}){Field out(dir+"/output-m"+std::to_string(width)+".u16le",2*N);
            for(size_t i=0;i<N;++i)b[i]=out.u16(i);
            reference(a.data(),b.data(),m,int(N),width);}
    }
    {
        std::vector<float>a(N),b(N);float m[10];
        for(size_t i=0;i<N;++i)a[i]=input.bytes[i];for(int j=0;j<10;++j)m[j]=mask.bytes[j];
        for(int width:{3,5,7,9}){Field out(dir+"/output-m"+std::to_string(width)+".u16le",2*N);
            for(size_t i=0;i<N;++i)b[i]=out.u16(i);
            reference(a.data(),b.data(),m,int(N),width);}
    }
    {
        std::vector<int16_t>a(N),b(N);int16_t m[10];
        for(size_t i=0;i<N;++i)a[i]=input.bytes[i];for(int j=0;j<10;++j)m[j]=mask.bytes[j];
        for(int width:{3,5,7,9}){Field out(dir+"/output-m"+std::to_string(width)+".u16le",2*N);
            for(size_t i=0;i<N;++i)b[i]=out.u16(i);
            reference(a.data(),b.data(),m,int(N),width);}
    }
    std::printf("WHOLE checks=%llu failures=%llu; all180 actual variants must additionally have byte-identical producer receipts\n",checks,failures);
    return failures?3:0;
  }catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 2;}
}
