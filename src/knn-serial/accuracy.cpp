// Validation-only independent metric/order oracle and literal source CPU checks.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "knn_kernels.h"

bool source_knn_serial(const float*,int,const float*,int,int,int,float*,int*);
void source_select(float*,int*,int,int,int);

struct Neighbor { float squared; long double exact; int index; };
static bool source_order(const Neighbor& a,const Neighbor& b) {
  return a.squared<b.squared || (a.squared==b.squared && a.index<b.index);
}
static bool exact_order(const Neighbor& a,const Neighbor& b) {
  return a.exact<b.exact || (a.exact==b.exact && a.index<b.index);
}
static void read_exact(FILE *file,void *data,size_t bytes) {
  if (fread(data,1,bytes,file)!=bytes) throw std::runtime_error("Truncated capture");
}

static float squared(const float *ref,int nr,const float *query,int nq,int dim,int r,int q) {
  float result=0;
  for (int d=0;d<dim;++d) {
    const float difference=ref[(size_t)d*nr+r]-query[(size_t)d*nq+q];
    result+=difference*difference;
  }
  return result;
}

static bool validate(int nr,int nq,int dim,int k,const std::vector<float>& ref,
                     const std::vector<float>& query,const std::vector<float>& actual,
                     const std::vector<int>& indices,const float *captured_cpu,
                     const int *captured_cpu_indices,bool raw_check)
{
  std::vector<float> source_distance((size_t)nq*nr),cpu_distance((size_t)nq*k);
  std::vector<int> source_indices((size_t)nq*k),cpu_indices((size_t)nq*k);
  if (!source_knn_serial(ref.data(),nr,query.data(),nq,dim,k,cpu_distance.data(),cpu_indices.data()))
    return false;
  size_t cpu_capture_bad=0;
  if (captured_cpu) {
    for (size_t i=0;i<cpu_distance.size();++i)
      cpu_capture_bad+=memcmp(&captured_cpu[i],&cpu_distance[i],sizeof(float))!=0 ||
                       captured_cpu_indices[i]!=cpu_indices[i];
  }
  std::vector<float> raw;
  if (raw_check) {
    raw.resize((size_t)nq*nr);
    knn_distance(ref.data(),nr,query.data(),nq,dim,raw.data());
  }
  size_t raw_bad=0,metric_bad=0,selection_bad=0,order_bad=0,geometric_topk_bad=0;
  size_t cpu_index_difference=0,real_rank_difference=0;
  long double max_metric_error=0;
  std::vector<Neighbor> neighbors(nr),geometric(nr);
  for (int q=0;q<nq;++q) {
    for (int r=0;r<nr;++r) {
      const size_t at=(size_t)r*nq+q;
      const float fp=squared(ref.data(),nr,query.data(),nq,dim,r,q);
      source_distance[at]=fp;
      if (raw_check) raw_bad+=memcmp(&raw[at],&fp,sizeof(float))!=0;
      long double real=0;
      for (int d=0;d<dim;++d) {
        long double delta=(long double)ref[(size_t)d*nr+r]-query[(size_t)d*nq+q];
        real+=delta*delta;
      }
      const long double error=std::fabs(std::sqrt((long double)fp)-std::sqrt(real));
      max_metric_error=std::max(max_metric_error,error);
      metric_bad+=!std::isfinite(fp) || error>0.001L; // unchanged source distance bound
      neighbors[r]={fp,real,r};
    }
    geometric=neighbors;
    // Full comparison sort is an independent validator, never production code.
    std::sort(neighbors.begin(),neighbors.end(),source_order);
    std::sort(geometric.begin(),geometric.end(),exact_order);
    for (int rank=0;rank<k;++rank) {
      const size_t out=(size_t)rank*nq+q;
      const int got=indices[out];
      const float expected=sqrtf(neighbors[rank].squared);
      selection_bad+=got!=neighbors[rank].index || memcmp(&actual[out],&expected,sizeof(float))!=0;
      cpu_index_difference+=got!=cpu_indices[out];
      real_rank_difference+=got!=geometric[rank].index;
      if (rank) {
        const int before=indices[(size_t)(rank-1)*nq+q];
        if (got<0 || got>=nr || before<0 || before>=nr) ++order_bad;
        else {
          float a=squared(ref.data(),nr,query.data(),nq,dim,before,q);
          float b=squared(ref.data(),nr,query.data(),nq,dim,got,q);
          order_bad+=a>b || (a==b && before>got);
        }
      }
    }
    // Independently certify geometric top-k up to original source distance
    // precision, without changing any selected source index or arithmetic.
    long double max_selected=0;
    std::vector<char> selected(nr,0);
    for (int rank=0;rank<k;++rank) {
      const int p=indices[(size_t)rank*nq+q];
      if (p<0 || p>=nr || selected[p]) { ++geometric_topk_bad;continue; }
      selected[p]=1;
      long double distance=0;
      for (int d=0;d<dim;++d) {
        long double delta=(long double)ref[(size_t)d*nr+p]-query[(size_t)d*nq+q];
        distance+=delta*delta;
      }
      max_selected=std::max(max_selected,std::sqrt(distance));
    }
    for (const Neighbor& p:geometric)
      if (!selected[p.index]) geometric_topk_bad+=std::sqrt(p.exact)+0.001L<max_selected;
  }
  source_select(source_distance.data(),source_indices.data(),nr,nq,k);
  for (size_t i=0;i<(size_t)nq*k;++i) source_distance[i]=sqrtf(source_distance[i]);
  size_t source_matrix_bad=0,source_index_bad=0;
  for (size_t i=0;i<source_distance.size();++i)
    source_matrix_bad+=memcmp(&actual[i],&source_distance[i],sizeof(float))!=0;
  for (size_t i=0;i<source_indices.size();++i) source_index_bad+=indices[i]!=source_indices[i];
  printf("shape=%dx%dx%d k=%d pairs=%zu source_cpu_capture_bad=%zu source_matrix_bad=%zu source_index_bad=%zu raw_bad=%zu metric_bad=%zu sorted_topk_bad=%zu order_bad=%zu geometric_topk_bad=%zu cpu_index_difference=%zu real_rank_difference=%zu max_metric_error=%.9Lg\n",
    nr,nq,dim,k,(size_t)nr*nq,cpu_capture_bad,source_matrix_bad,source_index_bad,
    raw_bad,metric_bad,selection_bad,order_bad,geometric_topk_bad,cpu_index_difference,
    real_rank_difference,max_metric_error);
  return !cpu_capture_bad && !source_matrix_bad && !source_index_bad && !raw_bad &&
         !metric_bad && !selection_bad && !order_bad && !geometric_topk_bad;
}

static bool full(const char *path) {
  FILE *file=fopen(path,"rb");
  if (!file) throw std::runtime_error("Cannot open native capture");
  int h[5];read_exact(file,h,sizeof(h));
  if (h[0]!=4096 || h[1]!=4096 || h[2]!=68 || h[3]!=20 || h[4]!=100)
    throw std::runtime_error("Unexpected full standard shape/repetitions");
  const int nr=h[0],nq=h[1],dim=h[2],k=h[3];
  std::vector<float> ref(nr*dim),query(nq*dim),cpu(nq*k),actual((size_t)nr*nq);
  std::vector<int> cpu_indices(nq*k),indices(nq*k);
  read_exact(file,ref.data(),ref.size()*sizeof(float));
  read_exact(file,query.data(),query.size()*sizeof(float));
  read_exact(file,cpu.data(),cpu.size()*sizeof(float));
  read_exact(file,cpu_indices.data(),cpu_indices.size()*sizeof(int));
  read_exact(file,actual.data(),actual.size()*sizeof(float));
  read_exact(file,indices.data(),indices.size()*sizeof(int));
  const bool exact_size=fgetc(file)==EOF;fclose(file);
  size_t rng_bad=0;
  srand(2);
  for (float value:ref) {
    float expected=(float)rand()/(float)RAND_MAX;
    rng_bad+=memcmp(&value,&expected,sizeof(float))!=0;
  }
  for (float value:query) {
    float expected=(float)rand()/(float)RAND_MAX;
    rng_bad+=memcmp(&value,&expected,sizeof(float))!=0;
  }
  printf("native_rng_bad=%zu exact_capture_size=%d\n",rng_bad,exact_size);
  return validate(nr,nq,dim,k,ref,query,actual,indices,cpu.data(),cpu_indices.data(),false)
         && exact_size && !rng_bad;
}

static bool fixtures() {
  const int shapes[6][4]={{1,1,1,1},{17,19,1,1},{33,17,17,20},
                          {35,31,68,20},{16,16,16,16},{31,33,3,20}};
  bool ok=true;
  for (const auto& s:shapes) for (int pattern=0;pattern<3;++pattern) {
    int nr=s[0],nq=s[1],dim=s[2],k=s[3];
    std::vector<float> ref(nr*dim),query(nq*dim);
    srand(2);
    for (float& x:ref) x=(float)rand()/(float)RAND_MAX;
    for (float& x:query) x=(float)rand()/(float)RAND_MAX;
    if (pattern==1) {
      for (float& x:ref) x=0;
      for (float& x:query) x=0;
    }
    if (pattern==2) {
      for (int d=0;d<dim;++d) {
        for (int r=0;r<nr;++r) ref[d*nr+r]=(r%2?-1.0f:1.0f)*(d%2?4.0f:3.0f);
        for (int q=0;q<nq;++q) query[d*nq+q]=0;
      }
    }
    std::vector<float> distance((size_t)nr*nq+16,-123);
    std::vector<int> indices((size_t)k*nq+16,-123);
    // Repeated calls must recompute and republish the complete matrix.
    for (int repeat=0;repeat<3;++repeat) {
      knn_pipeline(ref.data(),nr,query.data(),nq,dim,k,distance.data(),indices.data());
      std::vector<float> actual(distance.begin(),distance.begin()+(size_t)nr*nq);
      std::vector<int> out(indices.begin(),indices.begin()+(size_t)k*nq);
      ok &= validate(nr,nq,dim,k,ref,query,actual,out,nullptr,nullptr,true);
      if (pattern) for (int rank=0;rank<k;++rank) for (int q=0;q<nq;++q)
        ok &= indices[rank*nq+q]==rank;
      for (size_t i=(size_t)nr*nq;i<distance.size();++i) ok &= distance[i]==-123;
      for (size_t i=(size_t)k*nq;i<indices.size();++i) ok &= indices[i]==-123;
    }
  }
  // Hand-computable 3-4-5, zero-distance, and boundary tie fixture.
  const float r[8]={3,-3,0,6, 4,-4,0,8};
  const float q[2]={0,0};
  float d[4];int index[3];
  knn_pipeline(r,4,q,1,2,3,d,index);
  ok &= index[0]==2 && index[1]==0 && index[2]==1 && d[0]==0 && d[1]==5 && d[2]==5;
  return ok;
}

int main(int argc,char **argv) {
  try {
    const bool ok=argc==2?full(argv[1]):fixtures();
    puts(ok?"accuracy PASS":"accuracy FAIL");return ok?0:1;
  } catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what());return 1; }
}
