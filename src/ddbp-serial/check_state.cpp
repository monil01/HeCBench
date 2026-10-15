#include "math_oracle.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char**argv) {
  if(argc!=2){fprintf(stderr,"Usage: check_state actual.state\n");return 1;}
  DdbpState s={};if(!ddbp_read_state(argv[1],s)){fprintf(stderr,"Invalid DDBP state\n");return 1;}
  if(s.dims[0]==1996&&s.dims[1]==2457&&s.dims[2]==78&&s.dims[3]==1664&&s.dims[4]==2048&&s.dims[5]==15) {
    srand(123);for(size_t i=0;i<s.volume.size();++i)(void)rand();
    for(size_t i=0;i<s.raw.size();++i) {
      double value=(double)rand()/RAND_MAX;
      if(memcmp(&value,&s.raw[i],sizeof(double))){fprintf(stderr,"FAIL authentic source RNG offset/projection%zu\n",i);return 1;}
    }
    printf("PASS all%zuvolume-RNGdraws preserved and%zuactualprojectionRNGvalues bit-exact\n",s.volume.size(),s.raw.size());
  }
  ddbp_math_check(s,true);
}
