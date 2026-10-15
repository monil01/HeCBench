#include "trace.h"
#include "kernels.h"
int nw_trace(FILE *f,const int *output_itemsets,const int *reference,int max_cols,int penalty) {
  const int LIMIT=-999;
  if(!f || max_cols<2) return 1;
  fprintf(f,"print traceback value:\n");
  int i=max_cols-2,j=max_cols-2;
  fprintf(f,"%d ",output_itemsets[i*max_cols+j]);
  while(i>=0 && j>=0) {
    if(i==0 && j==0) return ferror(f)!=0;
    int nw,n,w;
    if(i>0 && j>0) {
      nw=output_itemsets[(i-1)*max_cols+j-1];
      w=output_itemsets[i*max_cols+j-1];
      n=output_itemsets[(i-1)*max_cols+j];
    } else if(i==0) {
      nw=n=LIMIT; w=output_itemsets[i*max_cols+j-1];
    } else {
      nw=w=LIMIT; n=output_itemsets[(i-1)*max_cols+j];
    }
    // Preserve source's THREE sequential ifs and subsequent value-based ties.
    int new_nw=nw+reference[i*max_cols+j];
    int new_w=w-penalty, new_n=n-penalty;
    int traceback=maximum(new_nw,new_w,new_n);
    if(traceback==new_nw) traceback=nw;
    if(traceback==new_w) traceback=w;
    if(traceback==new_n) traceback=n;
    fprintf(f,"%d ",traceback);
    if(traceback==nw) { --i; --j; }
    else if(traceback==w) --j;
    else if(traceback==n) --i;
    else { fprintf(stderr,"Source traceback made no progress\n"); return 1; }
  }
  fprintf(stderr,"Source traceback selected an out-of-matrix sentinel step\n");
  return 1;
}
