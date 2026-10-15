#include "ccs.h"
#include <fstream>
#include <sstream>
#include <string>
#include <cerrno>
// Validate shape before allocation/readgene, retaining original tab-header D.
void getmatrixsize(FILE *in,int *nn,int *DD) {
  if(!in) throw std::runtime_error("input file not open");
  char *line=nullptr;size_t capacity=0;
  ssize_t length=getline(&line,&capacity,in);
  int D=0,n=0;bool good=length>0;
  if(good) for(ssize_t j=0;j<length;++j) if(line[j]=='\t')++D;
  if(good) {
    std::istringstream header{std::string(line)};std::string field;int count=0;
    while(header>>field)++count;
    if(count!=D+1||length>=BUFFER_MAXSIZE)good=false;
  }
  if(D<1||D>MAXSAMPLE)good=false;
  while(good && (length=getline(&line,&capacity,in))>=0) {
    if(length>=BUFFER_MAXSIZE) {good=false;break;}
    std::istringstream row{std::string(line)};
    std::string token;
    if(!(row>>token)){good=false;break;}
    for(int j=0;j<D;++j) {
      if(!(row>>token)){good=false;break;}
      errno=0;char *end=nullptr;float x=strtof(token.c_str(),&end);
      if(errno||end==token.c_str()||*end||!std::isfinite(x)){good=false;break;}
    }
    if(row>>token)good=false;
    if(n==2147483647){good=false;break;}
    ++n;
  }
  free(line);fclose(in);
  if(!good||n==0)throw std::runtime_error("invalid expression matrix: finite rectangular rows and 1..200 samples required");
  *nn=n;*DD=D;
}
