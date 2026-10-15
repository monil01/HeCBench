#include "validation_checks.h"
#include "math_oracle.h"
#include <climits>

int main(int argc,char **argv) {
  if(argc!=2 && !(argc==3 && strcmp(argv[2],"--standard")==0)) {
    fprintf(stderr,"Usage: %s actual.state [--standard]\n",argv[0]);return 1;
  }
  FILE *f=fopen(argv[1],"rb");bp_require(f!=NULL,"actual native state present");
  char magic[8];uint32_t dims[3];
  bp_require(fread(magic,1,8,f)==8 && memcmp(magic,"BPSTA1\0\0",8)==0 && fread(dims,sizeof(dims),1,f)==1,"native state header");
  int in=dims[0],hid=dims[1],out=dims[2];
  bp_require(in>0 && in%16==0 && in<=INT_MAX/17-1 && hid==16 && out==1,"original kernel dimensions");
  if(argc==3)bp_require(in==65536,"exact original65536 input standard");
  BPRecord initial=read_record(f,in,hid,out,0),actual=read_record(f,in,hid,out,1),after_ref=read_record(f,in,hid,out,2);
  bp_require(fgetc(f)==EOF,"complete snapshot size/three phases only");fclose(f);
  BPRecord seed=independent_initial(in);compare_record(initial,seed);
  BPRecord expected=seed;source_production(expected);compare_record(actual,expected);
  source_native_reference(expected,seed);compare_record(after_ref,expected);
  MathPass first=math_pass(seed);check_math(seed,actual,first);
  MathPass second=math_pass(seed,&first);check_math(seed,after_ref,second,true);
  printf("PASS all actual initialization/production/native-reference states: %llu source/RNG/math checks, %llu exact finite scalar values\n",bp_checks,bp_values);
  printf("PASS original source quirks preserved: doubled feedforward; unique device bias vs per-block native bias; post-update native retraining\n");
}
