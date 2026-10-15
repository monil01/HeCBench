#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>
// Untimed actual persistent state evidence. Transient team scratch is not a
// persistent result; bounded stage/iteration fixtures test that math separately.
static void lda_dump(unsigned phase,unsigned repeat,unsigned rng_calls,
 int teams,int lanes,int topics,int words,int rows,int iters,
 const float *alpha,const float *beta,const float *gamma,const float *grad,
 const float *new_beta,const float *train,const float *validation,
 const int *cols,const int *indptr,const float *counts,const bool *mask,const int *locks){
  const char *prefix=std::getenv("LDA_STATE_DUMP");if(!prefix)return;
  std::string path=std::string(prefix)+"."+std::to_string(phase)+".state";
  FILE *f=std::fopen(path.c_str(),"wb");if(!f)throw std::runtime_error("Cannot open LDA state");
  uint64_t header[12]={phase,repeat,123,rng_calls,uint64_t(teams),uint64_t(lanes),uint64_t(topics),uint64_t(words),uint64_t(rows),uint64_t(iters),sizeof(float),sizeof(int)};
  bool ok=std::fwrite(header,sizeof(header),1,f)==1;
  ok=ok&&std::fwrite(alpha,4,topics,f)==size_t(topics);
  ok=ok&&std::fwrite(beta,4,size_t(topics)*words,f)==size_t(topics)*words;
  ok=ok&&std::fwrite(gamma,4,size_t(topics)*rows,f)==size_t(topics)*rows;
  ok=ok&&std::fwrite(grad,4,size_t(topics)*teams,f)==size_t(topics)*teams;
  ok=ok&&std::fwrite(new_beta,4,size_t(topics)*words,f)==size_t(topics)*words;
  ok=ok&&std::fwrite(train,4,teams,f)==size_t(teams);
  ok=ok&&std::fwrite(validation,4,teams,f)==size_t(teams);
  ok=ok&&std::fwrite(counts,4,words,f)==size_t(words);
  ok=ok&&std::fwrite(cols,4,words,f)==size_t(words);
  ok=ok&&std::fwrite(indptr,4,rows+1,f)==size_t(rows+1);
  ok=ok&&std::fwrite(locks,4,words,f)==size_t(words);
  for(int i=0;i<words&&ok;++i){unsigned char value=mask[i]?1:0;ok=std::fwrite(&value,1,1,f)==1;}
  int closed=std::fclose(f);if(!ok||closed)throw std::runtime_error("LDA state write failure");
}
