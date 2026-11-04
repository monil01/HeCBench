#include "trace.h"
#include "kernels.h"
int nw_trace(FILE *f,const int *output_itemsets,const int *reference,int max_cols,int penalty) {
  if(!f || max_cols<2 || penalty<=0 || output_itemsets[0]!=0) return 1;
  fprintf(f,"print traceback value:\n");
  int i=max_cols-1,j=max_cols-1;
  fprintf(f,"%d ",output_itemsets[i*max_cols+j]);
  while(i>0 || j>0) {
    const int score=output_itemsets[i*max_cols+j];
    // Choose a score-preserving edge, with diagonal/west/north tie priority.
    if(i>0 && j>0 && score==output_itemsets[(i-1)*max_cols+j-1]+reference[i*max_cols+j]) {
      --i; --j;
    } else if(j>0 && score==output_itemsets[i*max_cols+j-1]-penalty) {
      --j;
    } else if(i>0 && score==output_itemsets[(i-1)*max_cols+j]-penalty) {
      --i;
    } else { fprintf(stderr,"Traceback has no score-preserving predecessor\n"); return 1; }
    fprintf(f,"%d ",output_itemsets[i*max_cols+j]);
  }
  return ferror(f)!=0;
}
