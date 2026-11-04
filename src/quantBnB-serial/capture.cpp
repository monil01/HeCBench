#include "quant.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>
static size_t used(const char *root) {
  DIR *d=opendir(root);if(!d)throw std::runtime_error("capture directory missing");
  size_t bytes=0;while(dirent *e=readdir(d)){struct stat st;std::string p=std::string(root)+"/"+e->d_name;if(!stat(p.c_str(),&st)&&S_ISREG(st.st_mode))bytes+=st.st_size;}
  closedir(d);return bytes;
}
static bool same(const std::string &path,const void *p,size_t bytes) {
  FILE *f=std::fopen(path.c_str(),"rb");if(!f)return false;
  std::vector<unsigned char> block(65536);bool equal=true;
  for(size_t off=0;off<bytes;){size_t n=bytes-off<block.size()?bytes-off:block.size();if(std::fread(block.data(),1,n,f)!=n||std::memcmp(block.data(),(const char*)p+off,n)){equal=false;break;}off+=n;}
  if(equal)equal=std::fgetc(f)==EOF;
  std::fclose(f);return equal;
}
void record_field(const char *root,const char *label,const char *field,const void *p,size_t bytes) {
  if(!root)return;
  std::string name=std::string(field)+".bin",path=std::string(root)+"/"+name;
  const char *proof="whole-actual-byte-equal";
  if(!same(path,p,bytes)){
    struct stat st;
    if(!stat(path.c_str(),&st)){name=std::string(label)+"-"+name;path=std::string(root)+"/"+name;}
    if(!stat(path.c_str(),&st))throw std::runtime_error("refuse overwrite of retained actual bytes");
    if(used(root)+bytes>260000000)throw std::runtime_error("capture data budget exceeded; never sample");
    FILE *f=std::fopen(path.c_str(),"wb");if(!f)throw std::runtime_error("capture open");
    bool ok=std::fwrite(p,1,bytes,f)==bytes;if(std::fclose(f)||!ok)throw std::runtime_error("capture write");proof="full-actual-write";
  }
  FILE *f=std::fopen((std::string(root)+"/fields.tsv").c_str(),"a");if(!f)throw std::runtime_error("descriptor open");
  bool ok=std::fprintf(f,"%s\t%s\t%s\t%zu\t%s\n",label,field,name.c_str(),bytes,proof)>0;
  if(std::fclose(f)||!ok)throw std::runtime_error("descriptor write");
}
