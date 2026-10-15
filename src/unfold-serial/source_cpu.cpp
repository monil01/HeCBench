#include "unfold.h"
bool native_check(int n,int repeat,const int *input,const int *output) {
 bool ok=true;
 for(int i=0;i<n;i++){if(repeat*input[i]!=output[i]){ok=false;break;}}
 return ok;
}
