// Modified 2026-10-15, GPLv3: optional whole-actual-field evidence, outside timers.
#pragma once
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

struct Evidence {
  FILE *ledger=nullptr;
  const char *directory=nullptr;
  bool create=false;
  const float *canonical[6]={};
  size_t lengths[6]={};
  uint64_t fields=0,calls=0;
  static void fatal(const char *what) {std::perror(what);std::exit(2);}
  Evidence(int repeat,params p,size_t image_size,size_t offset_size,size_t output_size,
           unsigned long long final_seed) {
    directory=std::getenv("CAR_CAPTURE_DIR");
    if(!directory)return;
    const char *path=std::getenv("CAR_LEDGER");
    const char *mode=std::getenv("CAR_CAPTURE_MODE");
    if(!path||!mode||(std::strcmp(mode,"create")&&std::strcmp(mode,"compare")))fatal("capture configuration");
    create=!std::strcmp(mode,"create");
    ledger=std::fopen(path,"wbx");if(!ledger)fatal("exclusive ledger open");
    const uint64_t header[]={0x4341524556494431ULL,1,uint64_t(repeat),uint64_t(p.output_dim_b),
      uint64_t(p.output_dim_c),uint64_t(p.output_dim_h),uint64_t(p.output_dim_w),uint64_t(p.kernel_size),
      uint64_t(p.image_w),uint64_t(p.image_h),1,1,uint64_t(image_size),uint64_t(offset_size),
      uint64_t(output_size),uint64_t(final_seed),uint64_t(create)};
    write(header,sizeof(header));
  }
  void write(const void *data,size_t bytes) {
    if(ledger&&std::fwrite(data,1,bytes,ledger)!=bytes)fatal("evidence write");
  }
  void observe(int id,uint64_t iteration,const float *actual,size_t n) {
    if(!ledger)return;
    static const char *names[]={"image.f32","kernel.f32","offset_h.f32","offset_v.f32","output.f32","reference.f32"};
    int slot=id-1;size_t bytes=n*sizeof(float);
    if(!canonical[slot]) {
      char path[4096];int count=std::snprintf(path,sizeof(path),"%s/%s",directory,names[slot]);
      if(count<0||size_t(count)>=sizeof(path))fatal("capture path length");
      if(create) {
        FILE *file=std::fopen(path,"wbx");if(!file)fatal("exclusive actual array open");
        if(std::fwrite(actual,1,bytes,file)!=bytes)fatal("actual array write");
        if(std::fclose(file))fatal("actual array close");
      }
      int fd=::open(path,O_RDONLY);if(fd<0)fatal("canonical actual array open");
      struct stat st{};if(fstat(fd,&st)||uint64_t(st.st_size)!=bytes)fatal("actual array shape");
      void *mapped=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);::close(fd);
      if(mapped==MAP_FAILED)fatal("actual array mmap");
      canonical[slot]=static_cast<const float*>(mapped);lengths[slot]=bytes;
    }
    if(std::memcmp(canonical[slot],actual,bytes)) {
      uint64_t mismatches=0;
      for(size_t i=0;i<n;++i)if(std::memcmp(canonical[slot]+i,actual+i,sizeof(float)))++mismatches;
      std::fprintf(stderr,"actual evidence mismatch id%d iteration%llu mismatches%llu\n",id,
                   (unsigned long long)iteration,(unsigned long long)mismatches);std::exit(2);
    }
    const uint64_t record[]={uint64_t(id),iteration,uint64_t(n),0};write(record,sizeof(record));
    fields+=n;if(id==5)++calls;
    if(id==5) {std::printf("Observed actual call %llu complete_output_fields=%llu\n",
                 (unsigned long long)(iteration+1),(unsigned long long)n);std::fflush(stdout);}
  }
  void finish(float rmse) {
    if(!ledger)return;
    write(&rmse,sizeof(rmse));
    const uint64_t footer[]={calls,fields,0x434152454e443031ULL};write(footer,sizeof(footer));
    if(std::fclose(ledger))fatal("ledger close");
    ledger=nullptr;
    for(int i=0;i<6;++i)if(canonical[i])munmap(const_cast<float*>(canonical[i]),lengths[i]);
  }
};
