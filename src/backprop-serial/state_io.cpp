#include "state_io.h"
#include <cstdlib>
#include <stdint.h>

FILE *state_open(const BPNN *net) {
  const char *path=getenv("BP_STATE_PATH");
  if(!path) return NULL;
  FILE *f=fopen(path,"wb");
  if(!f) {perror(path);exit(1);}
  uint32_t dims[3]={(uint32_t)net->input_n,(uint32_t)net->hidden_n,(uint32_t)net->output_n};
  if(fwrite("BPSTA1\0\0",1,8,f)!=8 || fwrite(dims,sizeof(dims),1,f)!=1) {
    fprintf(stderr,"State header write failed\n");exit(1);
  }
  return f;
}
static bool array(FILE *f,const float *p,size_t count) {return fwrite(p,sizeof(float),count,f)==count;}
static bool matrix(FILE *f,float *const *p,int rows,int cols) {
  for(int i=0;i<rows;++i) if(!array(f,p[i],cols)) return false;
  return true;
}
bool state_record(FILE *f,unsigned phase,const BPNN *n,const float *w,const float *old,
                  const float *partial,float eo,float eh) {
  if(!f) return true;
  uint32_t tag=phase;
  int in=n->input_n,h=n->hidden_n,o=n->output_n;
  return fwrite(&tag,sizeof(tag),1,f)==1 && array(f,n->input_units,in+1) &&
    array(f,n->hidden_units,h+1) && array(f,n->output_units,o+1) &&
    array(f,n->hidden_delta,h+1) && array(f,n->output_delta,o+1) && array(f,n->target,o+1) &&
    matrix(f,n->input_weights,in+1,h+1) && matrix(f,n->hidden_weights,h+1,o+1) &&
    matrix(f,n->input_prev_weights,in+1,h+1) && matrix(f,n->hidden_prev_weights,h+1,o+1) &&
    array(f,w,(size_t)(in+1)*(h+1)) && array(f,old,(size_t)(in+1)*(h+1)) &&
    array(f,partial,(size_t)(in/BLOCK_SIZE)*WIDTH) && array(f,&eo,1) && array(f,&eh,1);
}
bool state_close(FILE *f) {return !f || fclose(f)==0;}
