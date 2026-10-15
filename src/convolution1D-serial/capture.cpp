#include "capture.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

// LOSSLESS observed-value codec, never an oracle or a production input.
// Every typed value must round-trip with ALL raw bits unchanged. In particular
// negative zero, fractions, NaN/Inf and out-of-range values cannot be hidden.
static uint16_t observed_integer(const void* data,int kind,size_t i,unsigned limit) {
    if(kind==8) {
        const double value=static_cast<const double*>(data)[i];
        if(!std::isfinite(value)||value<0||value>limit||std::floor(value)!=value)
            throw std::runtime_error("non-lossless FP64 capture domain");
        uint16_t v=static_cast<uint16_t>(value); double decoded=v;
        if(std::memcmp(&decoded,&value,sizeof value))throw std::runtime_error("FP64 raw roundtrip mismatch");
        return v;
    }
    if(kind==4) {
        const float value=static_cast<const float*>(data)[i];
        if(!std::isfinite(value)||value<0||value>limit||std::floor(value)!=value)
            throw std::runtime_error("non-lossless FP32 capture domain");
        uint16_t v=static_cast<uint16_t>(value); float decoded=v;
        if(std::memcmp(&decoded,&value,sizeof value))throw std::runtime_error("FP32 raw roundtrip mismatch");
        return v;
    }
    if(kind==2) {
        const int16_t value=static_cast<const int16_t*>(data)[i];
        if(value<0||unsigned(value)>limit)throw std::runtime_error("non-lossless INT16 capture domain");
        uint16_t v=static_cast<uint16_t>(value); int16_t decoded=v;
        if(std::memcmp(&decoded,&value,sizeof value))throw std::runtime_error("INT16 raw roundtrip mismatch");
        return v;
    }
    throw std::runtime_error("unknown capture type");
}
static void save(const char* root,const char* field,const void* data,int kind,
                 int N,int mask_width,int family,int bs,int calls,int encoding_bytes) {
    if(!root)return;
    std::string dir=std::string(root)+"/n"+std::to_string(N);
    std::filesystem::create_directories(dir);
    std::string path=dir+"/"+field;
    FILE* f=std::fopen(path.c_str(),"rb");
    bool reused=f!=nullptr;
    if(!f)f=std::fopen(path.c_str(),"wbx");
    if(!f)throw std::runtime_error("cannot open capture "+path);
    bool equal=true;
    constexpr size_t chunk=16384;
    unsigned char encoded[chunk*2],prior[chunk*2];
    for(size_t start=0;start<size_t(N);start+=chunk) {
        size_t count=std::min(chunk,size_t(N)-start);
        for(size_t j=0;j<count;++j) {
            unsigned limit=encoding_bytes==1?255:2295;
            uint16_t value=observed_integer(data,kind,start+j,limit);
            encoded[j*encoding_bytes]=value&255;
            if(encoding_bytes==2)encoded[j*2+1]=value>>8;
        }
        size_t bytes=count*encoding_bytes;
        if(reused) {
            if(std::fread(prior,1,bytes,f)!=bytes||std::memcmp(prior,encoded,bytes))equal=false;
        } else if(std::fwrite(encoded,1,bytes,f)!=bytes)equal=false;
    }
    if(reused&&std::fgetc(f)!=EOF)equal=false;
    if(std::fclose(f))equal=false;
    if(!equal)throw std::runtime_error("WHOLE observed capture mismatch "+path);
    std::printf("capture field=%s N=%d typebytes=%d mask=%d family=%d bs=%d actualcalls=%d rawbytes=%llu encodedbytes=%llu %s raw-roundtrip=ALL-BITS\n",
        field,N,kind,mask_width,family,bs,calls,
        static_cast<unsigned long long>(N)*kind,
        static_cast<unsigned long long>(N)*encoding_bytes,reused?"whole-byte-identical":"written");
}
void observe_input(const char* p,const void* a,int kind,int N,int M) {
    save(p,"input.u8",a,kind,N,M,-1,0,0,1);
}
void observe_mask(const char* p,const void* a,int kind,int N,int M) {
    save(p,"mask.u8",a,kind,N,M,-1,0,0,1);
}
void observe_output(const char* p,const void* a,int kind,int N,int M,int family,int bs,int calls) {
    std::string name="output-m"+std::to_string(M)+".u16le";
    save(p,name.c_str(),a,kind,N,M,family,bs,calls,2);
}
