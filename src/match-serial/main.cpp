// Matching test code by Marten Bjorkman aka Celebrandil.
// Complete plain-host lowering of all original progressive matching variants.
#include <cstring>
#include <cmath>
#include <iostream>
#include <vector>
#include <memory>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include "match_kernels.h"

// serial execution on a host
void MatchC1(float *h_pts1, float *h_pts2, float *h_score, int *h_index)
{
  std::memset(h_score, 0, sizeof(float)*NPTS);
  for (int p1=0;p1<NPTS;p1++) {
    for (int p2=0;p2<NPTS;p2++) {
      float score = 0.0f;
      for (int d=0;d<NDIM;d++)
	score += h_pts1[p1*NDIM + d]*h_pts2[p2*NDIM + d];
      if (score>h_score[p1]) {
	h_score[p1] = score;
	h_index[p1] = p2;
      }
    }
  }
}


// verify host and device results
int CheckMatches(int *h_index, int *h_index2, float *h_score, float *h_score2)
{
  int ndiff = 0;
  for (int i=0;i<NPTS;i++) {
    ndiff += (h_index[i] != h_index2[i]);
    if (h_index[i] != h_index2[i])
      std::cout << "  " << i << " " << h_index[i] << " " << h_index2[i] << " " << h_score[i] << " " << h_score2[i] << std::endl;
  }
  std::cout << "Number of incorrect matches: " << ndiff << std::endl;
  return ndiff;
}
      

static bool dump_values(const char *dir,const char *name,const void *data,size_t bytes) {
  if(!dir)return true;
  std::string path=std::string(dir)+"/"+name;
  FILE *f=fopen(path.c_str(),"wb");
  if(!f){perror(path.c_str());return false;}
  bool ok=fwrite(data,1,bytes,f)==bytes;
  if(fclose(f)!=0)ok=false;
  if(!ok)std::cerr<<"Cannot write "<<path<<std::endl;
  return ok;
}
int main(int argc,char *argv[]) {
  if(argc!=2){printf("Usage: %s <repeat>\n",argv[0]);return 1;}
  char *end=nullptr;errno=0;
  long value=strtol(argv[1],&end,10);
  if(errno||!*argv[1]||*end||value<=0||value>INT_MAX) {
    std::cerr<<"Invalid positive repeat count"<<std::endl;return 1;
  }
  const int repeat=(int)value;
  const char *audit_dir=getenv("MATCH_AUDIT_DIR");
  size_t space=sizeof(float)*NPTS*NDIM*2+8;
  std::vector<float> data(NPTS*NDIM*2+8);
  void *ptr=(void*)&data[0];
  float *h_pts1=(float*)std::align(32,sizeof(float)*NPTS*NDIM,ptr,space);
  ptr=(void*)&data[NPTS*NDIM];
  float *h_pts2=(float*)std::align(32,sizeof(float)*NPTS*NDIM,ptr,space);
  if(!h_pts1||!h_pts2)return 1;
  std::vector<int> h_index(NPTS),h_index2(NPTS);
  std::vector<float> h_score(NPTS),h_score2(NPTS);
  std::cout<<std::endl;
  int psize=sizeof(float)*NPTS;
  std::cout<<"Data size:   "<<2.0*psize*NDIM/1024/1024<<" MB"<<std::endl;
  // Original libc default rand state, interleaved draws and FP32 normalization.
  for(int i=0;i<NPTS;i++) {
    float sum1=0.0f,sum2=0.0f;
    for(int d=0;d<NDIM;d++) {
      sum1+=h_pts1[i*NDIM+d]=(float)rand()/RAND_MAX;
      sum2+=h_pts2[i*NDIM+d]=(float)rand()/RAND_MAX;
    }
    sum1=sqrt(NDIM)/sum1;sum2=sqrt(NDIM)/sum2;
    for(int d=0;d<NDIM;d++){h_pts1[i*NDIM+d]*=sum1;h_pts2[i*NDIM+d]*=sum2;}
  }
  if(!dump_values(audit_dir,"points1.bin",h_pts1,sizeof(float)*NPTS*NDIM)||
     !dump_values(audit_dir,"points2.bin",h_pts2,sizeof(float)*NPTS*NDIM))return 1;
  auto start=std::chrono::steady_clock::now();
  MatchC1(h_pts1,h_pts2,h_score.data(),h_index.data());
  auto finish=std::chrono::steady_clock::now();
  double delay=std::chrono::duration<double,std::milli>(finish-start).count();
  std::cout<<"MatchCPU1:   "<<delay<<" ms  "<<2.0*NPTS*NPTS*NDIM/delay/1024/1024<<" Gflops"<<std::endl;
  if(!dump_values(audit_dir,"cpu_scores.bin",h_score.data(),sizeof(float)*NPTS)||
     !dump_values(audit_dir,"cpu_indices.bin",h_index.data(),sizeof(int)*NPTS))return 1;
  void (*kernels[10])(const float*,const float*,float*,int*,int)={
    Match1,Match2,Match3,Match4,Match5,Match6,Match7,Match8,Match9,Match10};
  int incorrect=0;
  for(int variant=0;variant<10;++variant) {
    start=std::chrono::steady_clock::now();
    for(int iteration=0;iteration<repeat;++iteration)
      kernels[variant](h_pts1,h_pts2,h_score2.data(),h_index2.data(),NPTS);
    finish=std::chrono::steady_clock::now();
    delay=std::chrono::duration<double,std::milli>(finish-start).count()/repeat;
    std::cout<<"MatchSerial"<<variant+1<<":   "<<delay<<" ms  "
             <<2.0*NPTS*NPTS*NDIM/delay/1024/1024<<" Gflops"<<std::endl;
    incorrect+=CheckMatches(h_index.data(),h_index2.data(),h_score.data(),h_score2.data());
    char name[64];
    snprintf(name,sizeof(name),"variant%d_scores.bin",variant+1);
    if(!dump_values(audit_dir,name,h_score2.data(),sizeof(float)*NPTS))return 1;
    snprintf(name,sizeof(name),"variant%d_indices.bin",variant+1);
    if(!dump_values(audit_dir,name,h_index2.data(),sizeof(int)*NPTS))return 1;
  }
  return incorrect?1:0;
}
