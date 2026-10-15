#include "chi2.hpp"
#include <cmath>
Work work;
void chi2_kernel(unsigned rows,unsigned cols,int ncases,int ncontrols,int threads,
                 const unsigned char* dataT,float* h_results,ColumnState* states) {
  (void)rows;++work.calls;uint64_t reads=0;
  uint64_t groups=(uint64_t(cols)+threads-1)/threads;
  for(uint64_t group=0;group<groups;++group){++work.teams;
    for(int lane=0;lane<threads;++lane){++work.lanes;
      uint64_t tid=group*threads+lane;if(tid>=cols)continue;++work.columns;
      unsigned int i=static_cast<unsigned int>(tid);
      unsigned char y;
      int m,n;
      unsigned int p=0;
      int cases[3]={1,1,1};
      int controls[3]={1,1,1};
      int tot_cases=1;
      int tot_controls=1;
      int total=1;
      float chisquare=0.0f;
      float exp[3],Conexpected[3],Cexpected[3];
      float numerator1,numerator2;
      for(m=0;m<ncases;m++){
        y=dataT[(size_t)m*(size_t)cols+i];++reads;
        if(y=='0'){cases[0]++;}
        else if(y=='1'){cases[1]++;}
        else if(y=='2'){cases[2]++;}
      }
      for(n=ncases;n<ncases+ncontrols;n++){
        y=dataT[(size_t)n*(size_t)cols+i];++reads;
        if(y=='0'){controls[0]++;}
        else if(y=='1'){controls[1]++;}
        else if(y=='2'){controls[2]++;}
      }
      for(p=0;p<3;p++){
        tot_cases+=cases[p];tot_controls+=controls[p];
      }
      total=tot_cases+tot_controls;
      for(p=0;p<3;p++){
        exp[p]=(float)cases[p]+controls[p];
        Cexpected[p]=tot_cases*exp[p]/total;
        Conexpected[p]=tot_controls*exp[p]/total;
        numerator1=(float)cases[p]-Cexpected[p];
        numerator2=(float)controls[p]-Conexpected[p];
        chisquare+=numerator1*numerator1/Cexpected[p]+numerator2*numerator2/Conexpected[p];
      }
      h_results[i]=chisquare;
      if(states){for(p=0;p<3;++p){states[i].cases[p]=cases[p];states[i].controls[p]=controls[p];}states[i].value=chisquare;}
    }
  }
  work.reads+=reads;
}
bool native_verify(const float* ref,const float* actual,unsigned cols) {
  for(unsigned i=0;i<cols;++i)if(!std::isfinite(ref[i])||!std::isfinite(actual[i])||std::fabs(ref[i]-actual[i])>1e-4)return false;
  return true;
}
