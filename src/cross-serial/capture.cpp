#include "cross.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>
// Actual-data observer only, outside timing. No expected regeneration.
static size_t used(const char *root) {
  DIR *d=opendir(root);if (!d) throw std::runtime_error("capture directory missing");
  size_t total=0;
  while (dirent *e=readdir(d)) {
    struct stat s;std::string p=std::string(root)+"/"+e->d_name;
    if (stat(p.c_str(),&s)==0 && S_ISREG(s.st_mode)) total+=s.st_size;
  }
  closedir(d);return total;
}
static bool same(const std::string &path,const void *p,size_t bytes) {
  FILE *f=std::fopen(path.c_str(),"rb");if (!f) return false;
  std::vector<unsigned char> chunk(65536);
  bool ok=true;
  for (size_t off=0;off<bytes;) {
    size_t n=bytes-off<chunk.size()?bytes-off:chunk.size();
    if (std::fread(chunk.data(),1,n,f)!=n || std::memcmp(chunk.data(),(const char*)p+off,n)) {ok=false;break;}
    off+=n;
  }
  if (ok) ok=std::fgetc(f)==EOF;
  std::fclose(f);return ok;
}
void record_field(const char *root,const char *label,int dtype,const char *field,const void *p,size_t bytes) {
  if (!root) return;
  std::string name=(field[0]=='o'?"out":field)+std::string(dtype?"-f64.bin":"-f32.bin");
  std::string path=std::string(root)+"/"+name;
  const char *proof="whole-byte-equal";
  if (!same(path,p,bytes)) {
    struct stat st;
    if (stat(path.c_str(),&st)==0) {
      name=std::string(label)+"-"+std::to_string(dtype)+"-"+field+".bin";
      path=std::string(root)+"/"+name;
    }
    if (stat(path.c_str(),&st)==0) throw std::runtime_error("refuse overwriting actual capture");
    if (used(root)+bytes>1950000000ULL) throw std::runtime_error("capture actual bytes exceed reserved data budget");
    FILE *f=std::fopen(path.c_str(),"wb");if (!f) throw std::runtime_error("capture open");
    bool ok=std::fwrite(p,1,bytes,f)==bytes;
    if (std::fclose(f) || !ok) throw std::runtime_error("capture write");
    proof="full-actual-write";
  }
  FILE *f=std::fopen((std::string(root)+"/fields.tsv").c_str(),"a");
  if (!f) throw std::runtime_error("capture descriptor open");
  bool ok=std::fprintf(f,"%s\t%d\t%s\t%s\t%zu\t%s\n",label,dtype,field,name.c_str(),bytes,proof)>0;
  if (std::fclose(f) || !ok) throw std::runtime_error("capture descriptor write");
}
