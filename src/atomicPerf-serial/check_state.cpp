#include "math_oracle.h"
#include <cstring>
int main(int argc,char **argv) {
  if(argc!=3){fprintf(stderr,"Usage: %s result.bin repeat\n",argv[0]);return 2;}
  char *end;long r=strtol(argv[2],&end,10);
  if(*end||r<1||r>INT_MAX)return 2;
  FILE *f=fopen(argv[1],"rb");if(!f){perror(argv[1]);return 2;}
  unsigned long long checks=0;unsigned plateau=0;
  for(unsigned kind=0;kind<3;++kind)for(unsigned family=0;family<6;++family) {
    unsigned h[3];unsigned bytes=kind==0?8192:4096;
    if(fread(h,sizeof(h),1,f)!=1||h[0]!=kind||h[1]!=family||h[2]!=bytes){fprintf(stderr,"FAIL result header/type/shape\n");return 1;}
    for(unsigned slot=0;slot<1024;++slot) {
      double d=0;float s=0;int i=0;long double actual;
      if(kind==0){if(fread(&d,8,1,f)!=1)return 1;actual=d;}
      else if(kind==1){if(fread(&i,4,1,f)!=1)return 1;actual=i;}
      else {if(fread(&s,4,1,f)!=1)return 1;actual=s;}
      uint64_t count=global_count(family,1548288,r,slot);
      long double expected=expected_increment(slot+1,count,kind);
      if(!std::isfinite(actual)||actual!=expected){fprintf(stderr,"FAIL kind%u family%u slot%u got%.20Lg expected%.20Lg\n",kind,family,slot,actual,expected);return 1;}
      plateau+=kind==2&&actual==16777216.L&&count>16777216;
      ++checks;
    }
  }
  if(fgetc(f)!=EOF){fprintf(stderr,"FAIL trailing result data\n");return 1;}fclose(f);
  printf("PASS actual native %llu scalar outputs/all18arrays exact to independent count/overflow/binary-rounding math; FP32plateau slots=%u; repeat=%ld\n",checks,plateau,r);
}
