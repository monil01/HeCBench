#include "chi2.hpp"
#include <random>
#include <cstddef>
namespace pristine_helper {
#include "reference.h"
}
void source_vanilla(unsigned rows,unsigned cols,int cases,int controls,const unsigned char* data,float* result){pristine_helper::cpu_kernel(rows,cols,cases,controls,data,result);}
void source_generate(unsigned char* dataT,size_t size) {
  std::mt19937 gen(19937);
  std::uniform_int_distribution<> distrib(0,2);
  for(size_t i=0;i<size;i++)dataT[i]=distrib(gen)+'0';
}
// Literal original OMP TARGET loop, including the extra1 omitted by reference.h.
// Test only: separate from production and independently checked rationally.
void source_target(unsigned rows,unsigned cols,int ncases,int ncontrols,
                   const unsigned char* dataT,float* h_results,ColumnState* state) {
  (void)rows;
  for(int i=0;i<int(cols);i++) {
    unsigned char y;
    int m,n;
    unsigned int p=0;
    int cases[3]={1,1,1};
    int controls[3]={1,1,1};
    int tot_cases=1;
    int tot_controls=1;
    int total=1;
    float chisquare=0.0f;
    float exp[3];
    float Conexpected[3];
    float Cexpected[3];
    float numerator1;
    float numerator2;
    for(m=0;m<ncases;m++) {
      y=dataT[(size_t)m*(size_t)cols+i];
      if(y=='0'){cases[0]++;}
      else if(y=='1'){cases[1]++;}
      else if(y=='2'){cases[2]++;}
    }
    for(n=ncases;n<ncases+ncontrols;n++) {
      y=dataT[(size_t)n*(size_t)cols+i];
      if(y=='0'){controls[0]++;}
      else if(y=='1'){controls[1]++;}
      else if(y=='2'){controls[2]++;}
    }
    for(p=0;p<3;p++) {
      tot_cases+=cases[p];tot_controls+=controls[p];
    }
    total=tot_cases+tot_controls;
    for(p=0;p<3;p++) {
      exp[p]=(float)cases[p]+controls[p];
      Cexpected[p]=tot_cases*exp[p]/total;
      Conexpected[p]=tot_controls*exp[p]/total;
      numerator1=(float)cases[p]-Cexpected[p];
      numerator2=(float)controls[p]-Conexpected[p];
      chisquare+=numerator1*numerator1/Cexpected[p]+numerator2*numerator2/Conexpected[p];
    }
    h_results[i]=chisquare;
    if(state){for(p=0;p<3;++p){state[i].cases[p]=cases[p];state[i].controls[p]=controls[p];}state[i].value=chisquare;}
  }
}
// Arithmetic-only source probes for large-count quality diagnostics, not a
// production shortcut: normal kernel ALWAYS counts all actual genotype bytes.
float source_statistic(const int* cases,const int* controls) {
  int tot_cases=1,tot_controls=1;for(int p=0;p<3;++p){tot_cases+=cases[p];tot_controls+=controls[p];}int total=tot_cases+tot_controls;
  float chisquare=0;for(int p=0;p<3;++p){float exp=(float)cases[p]+controls[p];float ce=tot_cases*exp/total,qe=tot_controls*exp/total;float a=(float)cases[p]-ce,b=(float)controls[p]-qe;chisquare+=a*a/ce+b*b/qe;}return chisquare;
}
