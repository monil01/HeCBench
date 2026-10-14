// Original SLU OMP/CUDA right-looking sparse LU, explicit scalar launch phases.
#include <iostream>
#include <cmath>
#include <vector>
#include <stdexcept>
#include "symbolic.h"
#include "Timer.h"
using namespace std;
#define TMPMEMNUM 10353
#define Nstreams 16

static void factor_column(int threads,const unsigned* ptr,const unsigned* rows,
                          REAL* values,const unsigned* diagonal,unsigned col,
                          REAL* tmp,size_t slot,unsigned n,bool perturb,float pert) {
  unsigned count=ptr[col+1]-diagonal[col]-1;
  for(unsigned offset=0;offset<count;offset+=threads)
    for(int tid=0;tid<threads;++tid)if(unsigned(tid)+offset<count) {
      unsigned pos=diagonal[col]+tid+offset+1;
      // Preserve source positive perturbation and its original active-lane guard.
      if(perturb&&abs(values[diagonal[col]])<pert)values[diagonal[col]]=pert;
      if(values[diagonal[col]]==0)throw runtime_error("zero LU pivot");
      values[pos]/=values[diagonal[col]];
      tmp[slot*n+rows[pos]]=values[pos];
    }
}
static void clear_column(int threads,const unsigned* ptr,const unsigned* rows,
                         const unsigned* diagonal,unsigned col,REAL* tmp,
                         size_t slot,unsigned n) {
  unsigned count=ptr[col+1]-diagonal[col]-1;
  for(unsigned offset=0;offset<count;offset+=threads)
    for(int tid=0;tid<threads;++tid)if(unsigned(tid)+offset<count)
      tmp[slot*n+rows[diagonal[col]+tid+offset+1]]=0;
}
// One logical warp/team scans a sorted symbolic subcolumn. s is shared across
// chunks, with explicit complete pivot-load phase before any trailing updates.
static void update_subcolumn(int lanes,const unsigned* ptr,const unsigned* rows,
                             REAL* values,unsigned subcol,unsigned current,
                             const REAL* tmp,size_t slot,unsigned n) {
  REAL s=0;bool found=false;
  unsigned count=ptr[subcol+1]-ptr[subcol];
  for(unsigned offset=0;offset<count;offset+=lanes) {
    for(int lane=0;lane<lanes;++lane)if(unsigned(lane)+offset<count) {
      unsigned pos=ptr[subcol]+lane+offset;
      if(rows[pos]==current){s=values[pos];found=true;}
    }
    // Source implicit CUDA warp lockstep or explicit OMP team barrier.
    for(int lane=0;lane<lanes;++lane)if(unsigned(lane)+offset<count) {
      unsigned pos=ptr[subcol]+lane+offset,ridx=rows[pos];
      if(ridx>current) {
        if(!found)throw runtime_error("missing source subcolumn pivot broadcast");
        // Canonical ascending team/warp/chunk/lane scalar atomic linearization.
        values[pos]+=-tmp[slot*n+ridx]*s;
      }
    }
  }
  if(!found)throw runtime_error("missing symbolic U entry");
}

void RL(const int teams,const int threads,const unsigned* ptr,const unsigned* rows,
        REAL* values,const unsigned* diag,const unsigned* csrptr,const unsigned* csrcols,
        const unsigned* csrdiag,const int* level,REAL* tmp,const unsigned n,
        const int head,const int position) {
  for(int bid=0;bid<teams;++bid) {
    unsigned col=level[head+position+bid];
    factor_column(threads,ptr,rows,values,diag,col,tmp,bid,n,false,0);
    unsigned subcount=csrptr[col+1]-csrdiag[col]-1;
    for(unsigned woffset=0;woffset<subcount;woffset+=threads/32)
      for(int wid=0;wid<threads/32;++wid)if(unsigned(wid)+woffset<subcount) {
        unsigned subcol=csrcols[csrdiag[col]+wid+woffset+1];
        update_subcolumn(32,ptr,rows,values,subcol,col,tmp,bid,n);
      }
    clear_column(threads,ptr,rows,diag,col,tmp,bid,n);
  }
}
void RL_perturb(const int teams,const int threads,const unsigned* ptr,const unsigned* rows,
        REAL* values,const unsigned* diag,const unsigned* csrptr,const unsigned* csrcols,
        const unsigned* csrdiag,const int* level,REAL* tmp,const unsigned n,
        const int head,const int position,const float pert) {
  for(int bid=0;bid<teams;++bid) {
    unsigned col=level[head+position+bid];
    factor_column(threads,ptr,rows,values,diag,col,tmp,bid,n,true,pert);
    unsigned subcount=csrptr[col+1]-csrdiag[col]-1;
    for(unsigned woffset=0;woffset<subcount;woffset+=threads/32)
      for(int wid=0;wid<threads/32;++wid)if(unsigned(wid)+woffset<subcount)
        update_subcolumn(32,ptr,rows,values,csrcols[csrdiag[col]+wid+woffset+1],col,tmp,bid,n);
    clear_column(threads,ptr,rows,diag,col,tmp,bid,n);
  }
}
void RL_onecol_factorizeCurrentCol(const int teams,const int threads,const unsigned* ptr,
  const unsigned* rows,REAL* values,const unsigned* diag,const unsigned col,REAL* tmp,
  const int stream,const unsigned n) {
  if(teams!=1)throw runtime_error("source one-column launch requires one factor team");
  factor_column(threads,ptr,rows,values,diag,col,tmp,stream,n,false,0);
}
void RL_onecol_factorizeCurrentCol_perturb(const int teams,const int threads,const unsigned* ptr,
  const unsigned* rows,REAL* values,const unsigned* diag,const unsigned col,REAL* tmp,
  const int stream,const unsigned n,const float pert) {
  if(teams!=1)throw runtime_error("source one-column launch requires one factor team");
  factor_column(threads,ptr,rows,values,diag,col,tmp,stream,n,true,pert);
}
void RL_onecol_updateSubmat(const int teams,const int threads,const unsigned* ptr,
  const unsigned* rows,REAL* values,const unsigned* csrcols,const unsigned* csrdiag,
  const unsigned col,REAL* tmp,const int stream,const unsigned n) {
  for(int bid=0;bid<teams;++bid)
    update_subcolumn(threads,ptr,rows,values,csrcols[csrdiag[col]+bid+1],col,tmp,stream,n);
}
void RL_onecol_cleartmpMem(const int teams,const int threads,const unsigned* ptr,
  const unsigned* rows,const unsigned* diag,const unsigned col,REAL* tmp,
  const int stream,const unsigned n) {
  if(teams!=1)throw runtime_error("source one-column clear requires one team");
  clear_column(threads,ptr,rows,diag,col,tmp,stream,n);
}

void LUonDevice(Symbolic_Matrix& a,ostream& out,ostream& err,bool perturb) {
  unsigned n=a.n;
  // Preserve complete original scratch allocation/initialization, no team elision.
  vector<REAL> tmp(size_t(TMPMEMNUM)*n,REAL(0));
  float pert=0;
  if(perturb) {
    float norm=0;
    for(unsigned col=0;col<n;++col) {
      float sum=0;
      for(unsigned p=a.sym_c_ptr[col];p<a.sym_c_ptr[col+1];++p)sum+=abs(a.val[p]);
      if(norm<sum)norm=sum;
    }
    pert=3.45e-4*norm;
    out<<"Gaussian elimination with static pivoting (GESP)..."<<endl;
    out<<"1-Norm of A matrix is "<<norm<<", Perturbation value is "<<pert<<endl;
  }
  Timer timer;double time;timer.start();
  for(int lev=0;lev<a.num_lev;++lev) {
    int head=a.level_ptr[lev],size=a.level_ptr[lev+1]-head;
    if(size>16) {
      int threads=size>896?64:size>448?128:256;
      int position=0;
      while(size>0) {
        int teams=size>TMPMEMNUM?TMPMEMNUM:size;
        if(perturb)RL_perturb(teams,threads,a.sym_c_ptr.data(),a.sym_r_idx.data(),a.val.data(),
          a.l_col_ptr.data(),a.csr_r_ptr.data(),a.csr_c_idx.data(),a.csr_diag_ptr.data(),
          a.level_idx.data(),tmp.data(),n,head,position,pert);
        else RL(teams,threads,a.sym_c_ptr.data(),a.sym_r_idx.data(),a.val.data(),
          a.l_col_ptr.data(),a.csr_r_ptr.data(),a.csr_c_idx.data(),a.csr_diag_ptr.data(),
          a.level_idx.data(),tmp.data(),n,head,position);
        position+=TMPMEMNUM;size-=TMPMEMNUM;
      }
    } else {
      for(int offset=0;offset<size;offset+=Nstreams)
        for(int stream=0;stream<Nstreams;++stream)if(stream+offset<size) {
          unsigned col=a.level_idx[head+stream+offset];
          unsigned subcount=a.csr_r_ptr[col+1]-a.csr_diag_ptr[col]-1;
          if(perturb)RL_onecol_factorizeCurrentCol_perturb(1,256,a.sym_c_ptr.data(),a.sym_r_idx.data(),
            a.val.data(),a.l_col_ptr.data(),col,tmp.data(),stream,n,pert);
          else RL_onecol_factorizeCurrentCol(1,256,a.sym_c_ptr.data(),a.sym_r_idx.data(),
            a.val.data(),a.l_col_ptr.data(),col,tmp.data(),stream,n);
          if(subcount)RL_onecol_updateSubmat(subcount,256,a.sym_c_ptr.data(),a.sym_r_idx.data(),
            a.val.data(),a.csr_c_idx.data(),a.csr_diag_ptr.data(),col,tmp.data(),stream,n);
          RL_onecol_cleartmpMem(1,256,a.sym_c_ptr.data(),a.sym_r_idx.data(),a.l_col_ptr.data(),
            col,tmp.data(),stream,n);
        }
    }
  }
  timer.elapsedUserTime(time);
  out<<"Total LU kernel execution time: "<<time<<" ms"<<endl;
  for(REAL value:a.val)if(!isfinite(value)) {
    err<<"LU data check: NaN found!!"<<endl;throw runtime_error("nonfinite LU factor");
  }
}
