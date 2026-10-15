// Test-only deterministic failed-CAS injection. Never linked into main.
#include "types.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
static U64 replacement;static unsigned calls,checks;
U64 read_word(const void*p){U64 w;std::memcpy(&w,p,8);return w;}
U64 cas_word(void*p,U64 expected,U64 desired){
 if(calls++==0)std::memcpy(p,&replacement,8);
 U64 observed=read_word(p);if(observed==expected)std::memcpy(p,&desired,8);return observed;
}
static void check(bool ok){++checks;if(!ok)std::exit(1);}
int main(){
 U64 u=100;replacement=20;calls=0;check(atomic_min(&u,5ULL)==20&&u==5&&calls==2);
 u=0;replacement=3;calls=0;check(atomic_max(&u,10ULL)==3&&u==10&&calls==2);
 u=5;replacement=8;calls=0;check(atomic_add(&u,7ULL)==8&&u==15&&calls==2);
 S64 s=100;replacement=bits(-20LL);calls=0;check(atomic_min(&s,-50LL)==-20&&s==-50&&calls==2);
 s=-10;replacement=bits(-3LL);calls=0;check(atomic_max(&s,10LL)==-3&&s==10&&calls==2);
 s=5;replacement=bits(-8LL);calls=0;check(atomic_add(&s,7LL)==-8&&s==-1&&calls==2);
 double d=100;replacement=bits(20.0);calls=0;check(atomic_min(&d,5.0)==20&&d==5&&calls==2);
 d=0;replacement=bits(3.0);calls=0;check(atomic_max(&d,10.0)==3&&d==10&&calls==2);
 d=5;replacement=bits(8.0);calls=0;check(atomic_add(&d,7.0)==8&&d==15&&calls==2);
 d=5;replacement=0x7ff8000000000042ULL;calls=0;check(std::isnan(atomic_add(&d,7.0))&&std::isnan(d)&&calls==2);
 d=100;replacement=bits(2.0);calls=0;check(atomic_min(&d,5.0)==2&&d==2&&calls==1);
 d=0;replacement=bits(20.0);calls=0;check(atomic_max(&d,10.0)==20&&d==20&&calls==1);
 std::printf("PASS deterministic CAS retry/branch fixtures: %u\n",checks);
}
