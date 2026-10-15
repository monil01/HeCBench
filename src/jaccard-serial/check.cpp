// Whole actual artifact validator. Links ONLY source_cpu, never production.
#include "pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
static unsigned long long checks=0,failures=0;
static void require(bool ok,const char* label) {
  ++checks;if(!ok&&++failures<=10)std::fprintf(stderr,"FAIL %s\n",label);
}
static void read(const std::string& p,void* a,size_t bytes) {
  std::ifstream f(p,std::ios::binary);
  if(!f.read(static_cast<char*>(a),bytes)||f.peek()!=EOF)throw std::runtime_error("invalid whole field "+p);
}
static std::vector<float> floats(const std::string& dir,const std::string& name,size_t n) {
  std::vector<float>a(n);read(dir+"/"+name+".f32",a.data(),n*4);return a;
}
static void exact(const std::vector<float>& a,const std::vector<float>& b) {
  for(size_t i=0;i<a.size();++i){require(std::isfinite(a[i])&&std::isfinite(b[i]),"all source/actual finite");require(!std::memcmp(&a[i],&b[i],4),"bitwise full sourceCPU field");}
}
struct RNG {
  uint32_t s[31];int f=3,r=0;
  RNG(){int64_t v=2;s[0]=2;for(int i=1;i<31;++i){v=v*16807%2147483647;s[i]=v;}for(int i=0;i<310;++i)next();}
  uint32_t next(){uint32_t v=s[f]+s[r];s[f]=v;f=(f+1)%31;r=(r+1)%31;return v>>1;}
};
struct Error {
  const char* name;long double maximum=0;size_t bad=0,at=0;
  void add(float a,long double b,size_t i){++checks;long double error=std::fabs((long double)a-b);if(!std::isfinite(a)||!std::isfinite(b)||error>1e-5L)++bad;if(error>maximum){maximum=error;at=i;}}
  void finish(){std::printf("LD %s max_abs=%.12Lg at=%zu bad=%zu abs_tol=1e-5\n",name,maximum,at,bad);failures+=bad;}
};
int main(int argc,char**argv) {
 try {
  if(argc!=4&&argc!=5)throw std::runtime_error("check CAPTURE_DIR ROWS COLS [debug]");
  int n=std::stoi(argv[2]),cols=std::stoi(argv[3]);bool debug=argc==5;
  std::string dir=argv[1];
  auto dense=floats(dir,"dense",size_t(n)*cols);
  if(!debug){RNG independent;std::srand(2);for(float a:dense){uint32_t v=independent.next();require(v==uint32_t(std::rand()),"independent full glibc recurrence vs source replay");require(a==float(v%10),"ALL actual dense RNG and draw order");}}
  std::vector<int>ptr(n+1);read(dir+"/csr_ptr.i32",ptr.data(),ptr.size()*4);
  int e=ptr[n];if(ptr[0]||e<=0||e>size_t(n)*cols)throw std::runtime_error("invalid CSR pointer bounds");
  std::vector<int>ind(e);read(dir+"/csr_ind.i32",ind.data(),size_t(e)*4);
  auto val=floats(dir,"csr_val",e);
  int pos=0;
  for(int row=0;row<n;++row) {
    if(ptr[row]!=pos||ptr[row+1]<pos||ptr[row+1]>e)throw std::runtime_error("invalid CSR row pointer");
    for(int k=0;k<cols;++k)if(dense[size_t(row)*cols+k]!=0.f) {
      if(pos>=e||ind[pos]!=k||ind[pos]>=n||ind[pos]>=e||val[pos]!=dense[size_t(row)*cols+k])throw std::runtime_error("CSR/dense/feature-domain mismatch");
      require(!std::memcmp(&val[pos],&dense[size_t(row)*cols+k],4),"all actual CSR value bits");++pos;
    }
    if(pos!=ptr[row+1])throw std::runtime_error("incomplete CSR row");
  }
  require(pos==e,"all actual CSR entries");
  int words=(cols+63)/64;
  std::vector<uint64_t>sets(size_t(n)*words,0);
  for(int row=0;row<n;++row)for(int k=0;k<cols;++k)if(dense[size_t(row)*cols+k]!=0.f)sets[size_t(row)*words+k/64]|=uint64_t(1)<<(k%64);
  Graph g{n,e,ptr.data(),ind.data(),val.data()};
  for(bool weighted:{true,false}) {
    std::string tag=weighted?"weighted_":"unweighted_";
    auto fill=floats(dir,tag+"fill",e),work=floats(dir,tag+"work",n),wi=floats(dir,tag+"i",e),ws=floats(dir,tag+"s",e),out=floats(dir,tag+"j",e);
    std::vector<float>sf(e),sw(n),si(e),ss(e),sj(e);
    source_cpu(g,weighted,sf.data(),sw.data(),si.data(),ss.data(),sj.data());
    exact(fill,sf);exact(work,sw);exact(wi,si);exact(ws,ss);exact(out,sj);
    std::printf("SOURCE mode=%d ALL fill/work/intersection/sum/output bitwise PASS\n",weighted);
    Error ef{"fill"},ew{"work"},ei{"intersection"},es{"sum"},ej{"score"};
    std::vector<long double>ideal_work(n,0);
    for(int j=0;j<e;++j)ef.add(fill[j],weighted?(long double)(j+1)/e:1.L,j);
    for(int row=0;row<n;++row) {
      for(int k=0;k<cols;++k)if(sets[size_t(row)*words+k/64]&(uint64_t(1)<<(k%64)))ideal_work[row]+=weighted?(long double)(k+1)/e:1.L;
      ew.add(work[row],ideal_work[row],row);
    }
    for(int row=0;row<n;++row)for(int j=ptr[row];j<ptr[row+1];++j) {
      int col=ind[j];long double intersection=0,union_value=0;
      for(int b=0;b<words;++b) {
        uint64_t both=sets[size_t(row)*words+b]&sets[size_t(col)*words+b];
        uint64_t either=sets[size_t(row)*words+b]|sets[size_t(col)*words+b];
        if(!weighted) {
          while(both){both&=both-1;intersection+=1;}
          while(either){either&=either-1;union_value+=1;}
        } else for(int bit=0;bit<64&&b*64+bit<cols;++bit) {
          long double weight=(long double)(b*64+bit+1)/e;
          if(both&(uint64_t(1)<<bit))intersection+=weight;
          if(either&(uint64_t(1)<<bit))union_value+=weight;
        }
      }
      ei.add(wi[j],intersection,j);es.add(ws[j],ideal_work[row]+ideal_work[col],j);
      long double score=((long double)float(0.46)*val[j])*(intersection/union_value);
      ej.add(out[j],score,j);
      require(union_value>0&&intersection>=0&&intersection<=union_value,"actual positive union and weighted-set bounds");
      require(out[j]>=0&&out[j]<=(long double)float(0.46)*val[j]+1e-5L,"edge-scaled bound NOT blanket metric<=1");
      if(row==col)require(std::fabs((long double)out[j]-(long double)float(0.46)*val[j])<=1e-5L,"selfpair gamma*real value identity");
    }
    for(auto* error:{&ef,&ew,&ei,&es,&ej})error->finish();
  }
  std::printf("ALL checks=%llu failures=%llu\n",checks,failures);return failures?3:0;
 }catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 2;}
}
