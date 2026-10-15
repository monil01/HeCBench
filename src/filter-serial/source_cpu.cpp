#include "filter.h"
int filter_source(int *h_output,const int *input,int num_elems){
 int h_flt_count=0;
 for(int i=0;i<num_elems;i++)if(input[i]>0)h_output[h_flt_count++]=input[i];
 return h_flt_count;
}
