// Test-only source CPU and genuinely separate mathematical verification.
#include "ccs.h"
#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
pair_r cpu_compute(float*,float*,const char*,int,int,int,int,const float*);
void cpu_bicluster(const float*,int,int,int,float,char*,char*,float*,int*,int*,char*,char*);
void cpu_getmatrixsize(FILE*,int*,int*);
void cpu_readgene(char*,gn*,char**,int,int);
void cpu_print(FILE*,gn*,char**,int,int,int,double,bicl*,int,float);
static uint64_t checks=0, math_correlations=0;
static double max_correlation_error=0;
static void require(bool ok,const char *message) {
  ++checks;if(!ok)throw std::runtime_error(message);
}
static bool same(float a,float b) {return memcmp(&a,&b,4)==0;}
static void close(float actual,double expected) {
  if(std::isnan(expected)) {require(std::isnan(actual),"source singular correlation changed");return;}
  require(std::isfinite(actual)&&std::isfinite(expected),"nonfinite correlation");
  double err=std::fabs(actual-expected);max_correlation_error=std::max(max_correlation_error,err);
  require(err<=1e-3*std::max(1.0,std::fabs(expected)),"independent correlation exceeds runbook tolerance");
}
struct State {
  std::vector<float> score;
  std::vector<int> genes,samples;
  std::vector<char> sample,data,temp_sample,temp_data;
  Coverage coverage{};
  State(int n,int D,int b):score(b,1),genes(b),samples(b),sample(b*D,'0'),data(b*n,'0'),temp_sample(b*D,'0'),temp_data(b*n,'0'){}
};
static State actual(const std::vector<float>&a,int n,int D,int b,float threshold) {
  State s(n,D,b);ccs_coverage={};
  compute_bicluster(a.data(),n,b,D,threshold,s.sample.data(),s.data.data(),s.score.data(),s.genes.data(),s.samples.data(),s.temp_sample.data(),s.temp_data.data());
  s.coverage=ccs_coverage;return s;
}
static State literal(const std::vector<float>&a,int n,int D,int b,float threshold) {
  State s(n,D,b);
  cpu_bicluster(a.data(),n,b,D,threshold,s.sample.data(),s.data.data(),s.score.data(),s.genes.data(),s.samples.data(),s.temp_sample.data(),s.temp_data.data());
  return s;
}
static void compare(const State&a,const State&b,bool scratch) {
  require(a.score.size()==b.score.size(),"state shape");
  for(size_t i=0;i<a.score.size();++i) {
    require(same(a.score[i],b.score[i]),"candidate score mismatch");
    require(a.genes[i]==b.genes[i],"candidate gene count mismatch");
    require(a.samples[i]==b.samples[i],"candidate sample count mismatch");
  }
  for(size_t i=0;i<a.sample.size();++i)require(a.sample[i]==b.sample[i],"selected sample mask mismatch");
  for(size_t i=0;i<a.data.size();++i)require(a.data[i]==b.data[i],"selected gene mask mismatch");
  if(scratch) {
    for(size_t i=0;i<a.temp_sample.size();++i)require(a.temp_sample[i]==b.temp_sample[i],"scratch sample mask mismatch");
    for(size_t i=0;i<a.temp_data.size();++i)require(a.temp_data[i]==b.temp_data[i],"scratch gene mask mismatch");
  }
}
// Independent raw-moment covariance identity in long double, not source's
// float centered means/norm loops, with actual mask cardinality rather than
// trusting the caller's supplied width. Degenerate Pearson remains undefined.
static double pearson(const std::vector<float>&a,int D,int i,int k,const std::vector<char>&mask,bool selected) {
  ++math_correlations;
  long double x=0,y=0,xx=0,yy=0,xy=0;int count=0;
  for(int j=D-1;j>=0;--j) if((mask[j]=='1')==selected) {
    long double u=a[i*(D+1)+j],v=a[k*(D+1)+j];
    x+=u;y+=v;xx+=u*u;yy+=v*v;xy+=u*v;++count;
  }
  long double vx=count*xx-x*x,vy=count*yy-y*y,cov=count*xy-x*y;
  if(count<2||vx<=0||vy<=0)return std::numeric_limits<double>::quiet_NaN();
  return double(std::fabs(cov)/std::sqrt(vx*vy));
}
static State mathematics(const std::vector<float>&a,int n,int D,int b,float threshold) {
  State s(n,D,b);s.coverage.calls=1;
  for(int k=0;k<b;++k) {
    ++s.coverage.teams;
    for(int i=k+1;i<n;++i) {
      ++s.coverage.seed_pairs;
      std::vector<char> masks[3];int widths[3]={};
      for(auto &mask:masks)mask.assign(D,'0');
      for(int j=0;j<D;++j) {
        double x=double(a[k*(D+1)+j])-a[k*(D+1)+D];
        double y=double(a[i*(D+1)+j])-a[i*(D+1)+D];
        int category=x>=0&&y>=0?0:x<0&&y<0?1:x*y<0?2:-1;
        if(category>=0){masks[category][j]='1';++widths[category];}
      }
      for(int family=0;family<3;++family) {
        ++s.coverage.mask_branches;
        if(widths[family]<=minsample)continue;
        const auto &mask=masks[family];
        ++s.coverage.correlations;
        double rho=pearson(a,D,k,i,mask,true),outside=pearson(a,D,k,i,mask,false);
        if(!(rho>threshold))continue;
        ++s.coverage.seed_accepts;
        std::vector<char> members(n,'0');members[k]=members[i]='1';
        int count=2,total=1,different=outside>threshold?1:0;
        for(int trial=0;trial<n;++trial)if(trial!=k&&trial!=i) {
          ++s.coverage.augment_trials;
          int success=0,both=0;
          for(int member=0;member<n;++member)if(members[member]=='1') {
            ++s.coverage.correlations;
            double r=pearson(a,D,trial,member,mask,true);
            double other=pearson(a,D,trial,member,mask,false);
            if(!(r>threshold)){success=0;break;}
            ++success;if(other>threshold)++both;
          }
          if(success) {
            ++s.coverage.augment_accepts;
            members[trial]='1';++count;total+=success;different+=both;
          }
        }
        ++s.coverage.candidates;
        std::copy(mask.begin(),mask.end(),s.temp_sample.begin()+k*D);
        std::copy(members.begin(),members.end(),s.temp_data.begin()+k*n);
        float score=float(different)/float(total);
        if(score<.01f&&count>s.genes[k]&&count>mingene) {
          ++s.coverage.selections;
          s.score[k]=score;s.genes[k]=count;s.samples[k]=widths[family];
          std::copy(mask.begin(),mask.end(),s.sample.begin()+k*D);
          std::copy(members.begin(),members.end(),s.data.begin()+k*n);
        }
      }
    }
  }
  return s;
}
static void coverage(const Coverage&a,const Coverage&b,uint64_t repeats) {
#define FIELD(name) require(a.name==b.name*repeats,"physical coverage mismatch: " #name)
  FIELD(calls);FIELD(teams);FIELD(seed_pairs);FIELD(mask_branches);FIELD(correlations);
  FIELD(seed_accepts);FIELD(augment_trials);FIELD(augment_accepts);FIELD(candidates);FIELD(selections);
#undef FIELD
}
static void math_merge(State&s,const std::vector<float>&a,int n,int D,int b,float threshold,float overlap) {
  for(int k=0;k<b;++k)if(s.score[k]<.01f)for(int old=k+1;old<b;++old)if(s.score[old]<.01f) {
    int common=0,uni=0;
    std::vector<char> genes(n,'0'),samples(D,'0');
    for(int i=0;i<n;++i) {
      bool x=s.data[k*n+i]=='1',y=s.data[old*n+i]=='1';
      common+=x&&y;uni+=x||y;if(x||y)genes[i]='1';
    }
    for(int j=0;j<D;++j)if(s.sample[k*D+j]=='1'||s.sample[old*D+j]=='1')samples[j]='1';
    double observed=100.0*common/uni;float score=1;
    if(observed==100)score=s.score[k];
    else if(observed>=overlap) {
      int total=0,other=0,both=0,either=0;
      for(int i=0;i<n;++i)if(genes[i]=='1')for(int j=i+1;j<n;++j)if(genes[j]=='1') {
        bool inside=pearson(a,D,i,j,samples,true)>threshold;
        bool outside=pearson(a,D,i,j,samples,false)>threshold;
        total+=inside;other+=outside;both+=inside&&outside;either+=inside||outside;
      }
      if(either>0&&total>other)score=float(both)/either;
    }
    if(score<.01f) {
      for(int i=0;i<n;++i)if(genes[i]=='1'&&s.data[k*n+i]!='1'){s.data[k*n+i]='1';++s.genes[k];}
      for(int j=0;j<D;++j)if(samples[j]=='1'&&s.sample[k*D+j]!='1'){s.sample[k*D+j]='1';++s.samples[k];}
      s.score[k]=score;s.score[old]=1;
    }
  }
}
static std::string printed(State&s,const std::vector<float>&a,const std::vector<int>&indices,int n,int D,int b,float threshold,float overlap,bool source) {
  std::vector<gn> genes(n);std::vector<bicl> clusters(b);std::vector<char*>header(D+1,nullptr);
  for(int i=0;i<n;++i){genes[i].x=const_cast<float*>(a.data()+i*(D+1));genes[i].indx=indices[i];}
  for(int k=0;k<b;++k){clusters[k]={s.sample.data()+k*D,s.data.data()+k*n,s.samples[k],s.genes[k],s.score[k]};}
  FILE *f=tmpfile();require(f!=nullptr,"tmpfile failure");
  if(source)cpu_print(f,genes.data(),header.data(),n,D,b,threshold,clusters.data(),1,overlap);
  else printbicluster(f,genes.data(),header.data(),n,D,b,threshold,clusters.data(),1,overlap);
  for(int k=0;k<b;++k){s.score[k]=clusters[k].score;s.genes[k]=clusters[k].datacount;s.samples[k]=clusters[k].samplecount;}
  rewind(f);std::string output;char chunk[1024];size_t length;
  while((length=fread(chunk,1,sizeof(chunk),f)))output.append(chunk,length);
  fclose(f);return output;
}
static std::string math_output(const State&s,const std::vector<int>&indices,int n,int D,int b) {
  std::ostringstream out;
  for(int k=0;k<b;++k)if(s.score[k]<.01f&&s.genes[k]>mingene&&s.samples[k]>minsample) {
    for(int i=0;i<n;++i)if(s.data[k*n+i]=='1')out<<indices[i]<<' ';
    out<<'\n';for(int j=0;j<D;++j)if(s.sample[k*D+j]=='1')out<<j<<' ';
    out<<"\n\n";
  }
  return out.str();
}
static void assess(const std::vector<float>&a,const std::vector<int>&indices,int n,int D,int b,float threshold,float overlap,State &observed,uint64_t repeats,State *captured_post=nullptr) {
  for(int i=0;i<n;++i) {
    long double total=0;
    for(int j=D-1;j>=0;--j)total+=a[i*(D+1)+j];
    double exact=double(total/D),actual_mean=a[i*(D+1)+D];
    require(std::fabs(actual_mean-exact)<=1e-3*std::max(1.0,std::fabs(exact)),"independent row-mean mathematics mismatch");
  }
  State cpu=literal(a,n,D,b,threshold),math=mathematics(a,n,D,b,threshold);
  compare(observed,cpu,true);compare(observed,math,true);coverage(observed.coverage,math.coverage,repeats);
  State post=observed;
  auto output=printed(post,a,indices,n,D,b,threshold,overlap,false);
  auto source_output=printed(cpu,a,indices,n,D,b,threshold,overlap,true);
  math_merge(math,a,n,D,b,threshold,overlap);
  compare(post,cpu,false);compare(post,math,false);
  require(output==source_output,"literal source CPU printed output mismatch");
  require(output==math_output(math,indices,n,D,b),"independent printed indices/output mismatch");
  if(captured_post)compare(*captured_post,post,false);
  printf("Full state/source/math gate PASS: n=%d D=%d teams=%d physical_calls=%llu correlations=%llu\n",n,D,b,(unsigned long long)observed.coverage.calls,(unsigned long long)observed.coverage.correlations);
}
static void known_correlations() {
  const int D=24;
  std::vector<float>a(3*(D+1));std::vector<char>mask(D,'0');float x[D],y[D];
  for(int j=0;j<D;++j){a[j]=float(j%12);a[D+1+j]=j<12?3*a[j]+7:float((j*7)%11);a[2*(D+1)+j]=9;mask[j]=j<12?'1':'0';}
  auto r=compute(x,y,mask.data(),12,0,1,D,a.data());
  auto original=cpu_compute(x,y,mask.data(),12,0,1,D,a.data());
  require(same(r.r,original.r)&&same(r.n_r,original.n_r),"literal FP32 Pearson mismatch");
  close(r.r,1);close(r.n_r,pearson(a,D,0,1,mask,false));
  for(int j=0;j<12;++j)a[D+1+j]=-2*a[j]+1;
  r=compute(x,y,mask.data(),12,0,1,D,a.data());close(r.r,1);
  r=compute(x,y,mask.data(),12,0,2,D,a.data());
  require(std::isnan(r.r),"constant-gene Pearson must remain undefined");
  printf("Known affine/anticorrelation/complement/constant-singular Pearson gates PASS\n");
}
static void fixtures() {
  known_correlations();
  const int shapes[][2]={{11,22},{12,24},{19,23},{23,42},{31,200}};
  for(const auto &shape:shapes)for(int mode=0;mode<3;++mode) {
    int n=shape[0],D=shape[1],b=n;std::vector<float>a(n*(D+1));std::vector<int>index(n);
    for(int i=0;i<n;++i) {
      index[i]=n-1-i;float total=0;
      for(int j=0;j<D;++j){float v=float(((i+3)*(j+7)*13)%43-21);if(j<D/2&&i<n-2)v=float(j%7)*(mode==2&&i%2?-1.f:1.f)+float(i%3);if(mode==1&&j%11==0)v=0;a[i*(D+1)+j]=v;total+=v;}
      a[i*(D+1)+D]=total/D;
    }
    State result=actual(a,n,D,b,.9f);assess(a,index,n,D,b,.9f,50,result,1);
  }
  // Known partial-overlap merge: two 11-gene groups, eight common, union 14;
  // perfectly affine selected subset, mutually distinct one-hot complements.
  {
    int n=14,D=42,b=2;std::vector<float>a(n*(D+1));std::vector<int>index(n);
    for(int i=0;i<n;++i){index[i]=i;for(int j=0;j<D;++j)a[i*(D+1)+j]=j<12?float(j+i):float(j-12==i);}
    State initial(n,D,b);initial.score[0]=initial.score[1]=0;
    initial.genes[0]=initial.genes[1]=11;initial.samples[0]=initial.samples[1]=12;
    for(int i=0;i<11;++i)initial.data[i]='1';
    for(int i=3;i<14;++i)initial.data[n+i]='1';
    for(int j=0;j<12;++j)initial.sample[j]=initial.sample[D+j]='1';
    State p=initial,cpu=initial,math=initial;
    auto output=printed(p,a,index,n,D,b,.9f,50,false);
    require(output==printed(cpu,a,index,n,D,b,.9f,50,true),"known merge source output mismatch");
    math_merge(math,a,n,D,b,.9f,50);compare(p,cpu,false);compare(p,math,false);
    require(p.genes[0]==14&&p.samples[0]==12&&p.score[1]==1,"known partial-overlap union/count/deletion mismatch");
    require(output==math_output(math,index,n,D,b),"known partial-overlap output mapping mismatch");
    printf("Known partial-overlap/Jaccard/union/deletion/output gate PASS\n");
  }
}
static void source_inputs(const char *path,std::vector<float>&a,std::vector<int>&index,int &n,int &D) {
  FILE *f=fopen(path,"r");require(f!=nullptr,"source input open");
  cpu_getmatrixsize(f,&n,&D);require(n>0&&D>0&&D<=MAXSAMPLE,"source matrix shape");
  std::vector<gn>genes(n);std::vector<char*>head(D+1,nullptr);
  for(auto &gene:genes)gene.x=(float*)calloc(D+1,sizeof(float));
  cpu_readgene(const_cast<char*>(path),genes.data(),head.data(),n,D);
  a.resize(n*(D+1));index.resize(n);
  for(int i=0;i<n;++i){std::copy(genes[i].x,genes[i].x+D+1,a.begin()+i*(D+1));index[i]=genes[i].indx;free(genes[i].x);free(genes[i].id);}
  for(char *p:head)free(p);
}
static void read(FILE*f,void*p,size_t size,size_t count){if(fread(p,size,count,f)!=count)throw std::runtime_error("short snapshot");}
static void captured(const char*path,const char*input,const char*output=nullptr) {
  FILE *f=fopen(path,"rb");require(f!=nullptr,"snapshot open");
  int h[5];float thr,overlap;Coverage count;
  read(f,h,4,5);read(f,&thr,4,1);read(f,&overlap,4,1);read(f,&count,sizeof(count),1);
  require(h[0]==0x43435331&&h[1]>0&&h[2]>0&&h[2]<=MAXSAMPLE&&h[3]>0&&h[3]<=h[1]&&h[4]>0,"invalid snapshot header");
  int n=h[1],D=h[2],b=h[3];
  std::vector<float>a(n*(D+1)),original;std::vector<int>index(n),original_index;
  read(f,a.data(),4,a.size());read(f,index.data(),4,index.size());
  State result(n,D,b),post(n,D,b);result.coverage=count;
  read(f,result.score.data(),4,b);read(f,result.genes.data(),4,b);read(f,result.samples.data(),4,b);
  read(f,result.sample.data(),1,result.sample.size());read(f,result.data.data(),1,result.data.size());
  read(f,result.temp_sample.data(),1,result.temp_sample.size());read(f,result.temp_data.data(),1,result.temp_data.size());
  for(int k=0;k<b;++k){read(f,&post.score[k],4,1);read(f,&post.genes[k],4,1);read(f,&post.samples[k],4,1);read(f,post.sample.data()+k*D,1,D);read(f,post.data.data()+k*n,1,n);}
  uint64_t trace_count;read(f,&trace_count,sizeof(trace_count),1);
  require(trace_count==count.correlations,"actual correlation trace coverage differs from executed count");
  std::vector<PairTrace> traces(trace_count);read(f,traces.data(),sizeof(PairTrace),traces.size());
  require(fgetc(f)==EOF,"snapshot trailing bytes");fclose(f);
  int on,od;source_inputs(input,original,original_index,on,od);
  require(on==n&&od==D,"actual/source input shape differs");
  for(size_t i=0;i<a.size();++i)require(same(a[i],original[i]),"actual parsed/sorted FP32 source input mismatch");
  for(int i=0;i<n;++i)require(index[i]==original_index[i],"actual source gene index mapping mismatch");
  assess(a,index,n,D,b,thr,overlap,result,h[4],&post);
  uint64_t singular=0;
  for(const auto &t:traces) {
    require(t.lhs>=0&&t.lhs<n&&t.rhs>=0&&t.rhs<n&&t.seed_lhs>=0&&t.seed_lhs<b&&t.seed_rhs>t.seed_lhs&&t.seed_rhs<n&&t.family>=0&&t.family<3,"actual correlation indices out of range");
    std::vector<char>mask(D,'0');int width=0;
    for(int j=0;j<D;++j) {
      bool actual_bit=(t.mask[j/64]>>(j%64))&1;
      double x=double(a[t.seed_lhs*(D+1)+j])-a[t.seed_lhs*(D+1)+D];
      double y=double(a[t.seed_rhs*(D+1)+j])-a[t.seed_rhs*(D+1)+D];
      int category=x>=0&&y>=0?0:x<0&&y<0?1:x*y<0?2:-1;
      require(actual_bit==(category==t.family),"actual shared-published sample mask differs from independent sign geometry");
      if(actual_bit){mask[j]='1';++width;}
    }
    require(width==t.width,"actual correlation width differs from actual mask cardinality");
    float x[MAXSAMPLE],y[MAXSAMPLE];
    pair_r source=cpu_compute(x,y,mask.data(),width,t.lhs,t.rhs,D,a.data());
    require(same(t.selected,source.r)&&same(t.complement,source.n_r),"actual per-call correlation differs from literal source FP32 body");
    double inside=pearson(a,D,t.lhs,t.rhs,mask,true),outside=pearson(a,D,t.lhs,t.rhs,mask,false);
    close(t.selected,inside);close(t.complement,outside);
    singular+=std::isnan(inside);singular+=std::isnan(outside);
  }
  printf("ALL actual correlation traces source/independent math PASS: records=%llu results=%llu singular_source_cases=%llu\n",(unsigned long long)trace_count,(unsigned long long)(2*trace_count),(unsigned long long)singular);
  if(output) {
    std::ifstream text(output,std::ios::binary);require(bool(text),"actual output open");
    std::ostringstream buffer;buffer<<text.rdbuf();
    require(buffer.str()==math_output(post,index,n,D,b),"actual native output bytes differ from independently verified post-merge indices");
    printf("Actual native index-output bytes independently verified PASS\n");
  }
  printf("Actual complete input/sorted means/mapping/pre/post-selected/scratch/state/output/math coverage PASS\n");
}
int main(int argc,char **argv) {
  try {
    if(argc==3&&strcmp(argv[1],"--data")==0) {
      std::vector<float>a;std::vector<int>indices;int n,D;source_inputs(argv[2],a,indices,n,D);
      int b=std::min(n,50);State s=actual(a,n,D,b,.9f);assess(a,indices,n,D,b,.9f,100,s,1);
      printf("Source-data one-call diagnostic only, not a reduced original native standard\n");
    } else if(argc==3||argc==4)captured(argv[1],argv[2],argc==4?argv[3]:nullptr);
    else {require(argc==1,"usage: check [snapshot input [index-output]] or check --data input");fixtures();}
    printf("CCS source/independent gates PASS checks=%llu math_correlations=%llu max_abs_correlation=%.9g\n",(unsigned long long)checks,(unsigned long long)math_correlations,max_correlation_error);return 0;
  }catch(const std::exception&e){fprintf(stderr,"CCS check FAIL: %s (checks=%llu)\n",e.what(),(unsigned long long)checks);return 1;}
}
