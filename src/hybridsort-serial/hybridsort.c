#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <climits>
#include <ctime>
#include <chrono>
#include <vector>
#include <stdexcept>
#include "bucketsort.h"
#include "mergesort.h"

#define SIZE (50000000)
static_assert(sizeof(float)==4 && sizeof(int)==4 && sizeof(unsigned)==4 && sizeof(float4)==16,
              "source requires scalar FP32/int32 and four-scalar float4");
int compare(const void* a,const void* b) {
  if(*static_cast<const float*>(a)<*static_cast<const float*>(b))return -1;
  if(*static_cast<const float*>(a)>*static_cast<const float*>(b))return 1;
  return 0;
}
static void binaryExport(const char* name,const float* data,int n) {
  const char* path=std::getenv(name);if(!path)return;
  FILE* file=std::fopen(path,"wb");if(!file)throw std::runtime_error("cannot open binary export");
  const bool written=std::fwrite(data,sizeof(float),n,file)==unsigned(n);
  const bool closed=std::fclose(file)==0;
  if(!written||!closed)throw std::runtime_error("binary export failed");
}
static void textExport(const char* path,const float* data,int n) {
  FILE* file=std::fopen(path,"w");if(!file)throw std::runtime_error("cannot open source text output");
  bool written=true;
  for(int i=0;i<n;++i)if(std::fprintf(file,"%f ",data[i])<0){written=false;break;}
  const bool closed=std::fclose(file)==0;
  if(!written||!closed)throw std::runtime_error("source text output failed");
}
int main(int argc,char** argv) try {
  if(argc!=2) {std::printf("Usage: %s <r|input-file>\n",argv[0]);return 1;}
  int n=0;const bool random=std::strcmp(argv[1],"r")==0;
  if(random)n=SIZE;
  else {
    FILE* file=std::fopen(argv[1],"r");
    if(!file) {std::printf("Error reading file \n");return 1;}
    float value;int status;
    while((status=std::fscanf(file,"%f",&value))==1) {
      if(!std::isfinite(value)||n>=INT_MAX/4-DIVISIONS*4) {
        std::fclose(file);throw std::invalid_argument("nonfinite/oversized source input");
      }
      ++n;
    }
    const bool error=std::ferror(file);std::fclose(file);
    if(status!=EOF||error||n==0)throw std::invalid_argument("empty or malformed source input file");
  }
  std::printf("Sorting list of %d floats.\n",n);
  const size_t capacity=size_t(n)+DIVISIONS*4;
  std::vector<float> input(capacity),reference(capacity),output(capacity);
  float minimum=FLT_MAX,maximum=-FLT_MAX;
  if(random) {
    for(int i=0;i<n;++i) {
      input[i]=(float)std::rand()/RAND_MAX; // original RNG, no srand added
      minimum=std::fmin(input[i],minimum);maximum=std::fmax(input[i],maximum);
    }
  } else {
    FILE* file=std::fopen(argv[1],"r");if(!file)throw std::runtime_error("cannot reopen source input");
    bool ok=true;
    for(int i=0;i<n;++i) {
      if(std::fscanf(file,"%f",&input[i])!=1||!std::isfinite(input[i])) {ok=false;break;}
      minimum=std::fmin(input[i],minimum);maximum=std::fmax(input[i],maximum);
    }
    std::fclose(file);if(!ok)throw std::runtime_error("source input changed while reading");
  }
  binaryExport("HYBRIDSORT_INPUT",input.data(),n);
  // Original mandatory input artifact, full50m in random mode. File mode
  // previously overread to fixed SIZE; only actual input records are meaningful.
  textExport("./hybridinput.txt",input.data(),n);
  std::memcpy(reference.data(),input.data(),size_t(n)*sizeof(float));
  int sizes[DIVISIONS],nulls[DIVISIONS];unsigned offsets[DIVISIONS+1];
  auto first=std::chrono::steady_clock::now();
  bucketSort(input.data(),output.data(),n,sizes,nulls,minimum,maximum,offsets);
  auto second=std::chrono::steady_clock::now();
  int padded=0;for(int i=0;i<DIVISIONS;++i)padded+=sizes[i]*4;
  auto third=std::chrono::steady_clock::now();
  float* sorted=reinterpret_cast<float*>(runMergeSort(padded,DIVISIONS,
      reinterpret_cast<float4*>(output.data()),reinterpret_cast<float4*>(input.data()),
      sizes,nulls,offsets));
  auto fourth=std::chrono::steady_clock::now();
  float bucketMs=std::chrono::duration_cast<std::chrono::nanoseconds>(second-first).count()*1e-6f;
  float mergeMs=std::chrono::duration_cast<std::chrono::nanoseconds>(fourth-third).count()*1e-6f;
  std::printf("GPU execution time: %0.3f ms  \n",bucketMs+mergeMs);
  std::printf("  --Bucketsort execution time: %0.3f ms \n",bucketMs);
  std::printf("  --Mergesort execution time: %0.3f ms \n",mergeMs);
  clock_t start=std::clock();
  // EXACT original CPU comparator/reference, never used as hybrid production.
  std::qsort(reference.data(),n,sizeof(float),compare);
  float cpuMs=(std::clock()-start)*1000.0f/CLOCKS_PER_SEC;
  std::printf("CPU execution time: %0.3f ms  \n",cpuMs);
  std::printf("Checking result...");
  int errors=0;
  for(int i=0;i<n;++i)if(reference[i]!=sorted[i]||!std::isfinite(sorted[i])) {
    std::printf("Sort missmatch on element %d: \n",i);
    std::printf("CPU = %f : GPU = %f\n",reference[i],sorted[i]);++errors;break;
  }
  std::printf(errors?"FAILED.\n":"PASSED.\n");
  binaryExport("HYBRIDSORT_RESULTS",sorted,n);
#ifdef OUTPUT
  // Source wrote an arbitrary ping-pong scratch pointer instead of its result.
  textExport("./hybridoutput.txt",sorted,n);
#endif
  return errors?1:0;
} catch(const std::exception& error) {std::fprintf(stderr,"ERROR: %s\n",error.what());return 1;}



