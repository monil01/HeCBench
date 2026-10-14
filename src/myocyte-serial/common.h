#ifndef __COMMON
#define __COMMON

#define fp float

#define NUMBER_THREADS 2

#define EQUATIONS 91
#define PARAMETERS 18

// Private validation builds may record every stage; native builds do no audit work.
#ifndef MYOCYTE_AUDIT
#define MYOCYTE_AUDIT(tag, data, count) ((void)0)
#endif


#endif

