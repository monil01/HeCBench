#include "wallace_kernel.h"
#define mul24(a,b) (a)*(b)

void Hadamard4x4a(float &p, float &q, float &r, float &s)
{
  float t = (p + q + r + s) / 2.f;
  p = p - t;
  q = q - t;
  r = t - r;
  s = t - s;
}

void Hadamard4x4b(float &p, float &q, float &r, float &s)
{
  float t = (p + q + r + s) / 2.f;
  p = t - p;
  q = t - q;
  r = r - t;
  s = s - t;
}


void rng_wallace(const unsigned m_seed,float *__restrict__ globalPool,
 float *__restrict__ randomNumbers,const float *chi2Corrections,unsigned blocks)
{
  if(!blocks || blocks>WALLACE_NUM_BLOCKS) {
    fprintf(stderr,"Unsupported Wallace block count\n");exit(1);
  }
  for(unsigned gid=0;gid<blocks;++gid) {
    float pool[WALLACE_POOL_SIZE+WALLACE_CHI2_SHARED_SIZE];
    unsigned t_seed[WALLACE_NUM_THREADS];
    for(unsigned lid=0;lid<WALLACE_NUM_THREADS;++lid) {
      const unsigned offset=mul24(WALLACE_POOL_SIZE,gid);
      for(unsigned i=0;i<8;++i)
        pool[lid+WALLACE_NUM_THREADS*i]=globalPool[offset+lid+WALLACE_NUM_THREADS*i];
      t_seed[lid]=m_seed;
    }
    // All shared pool loads before the original first barrier.
    for(unsigned loop=0;loop<WALLACE_NUM_OUTPUTS_PER_RUN;++loop) {
      for(unsigned lid=0;lid<WALLACE_NUM_THREADS;++lid)
        t_seed[lid]=(1664525U*t_seed[lid]+1013904223U)&0xFFFFFFFF;
      pool[WALLACE_CHI2_OFFSET]=chi2Corrections[mul24(gid,WALLACE_NUM_OUTPUTS_PER_RUN)+loop];
      // Source lane0 correction write is complete before any lane reads it.
      for(unsigned lid=0;lid<WALLACE_NUM_THREADS;++lid) {
        unsigned intermediate_address=mul24(loop,8*WALLACE_TOTAL_NUM_THREADS)+
          mul24(8*WALLACE_NUM_THREADS,gid)+lid;
        float chi2CorrAndScale=pool[WALLACE_CHI2_OFFSET];
        for(unsigned i=0;i<8;++i)
          randomNumbers[intermediate_address+i*WALLACE_NUM_THREADS]=pool[mul24(i,WALLACE_NUM_THREADS)+lid]*chi2CorrAndScale;
      }
      for(unsigned pass=0;pass<WALLACE_NUM_POOL_PASSES;++pass) {
        float gathered[8][WALLACE_NUM_THREADS];
        for(unsigned lid=0;lid<WALLACE_NUM_THREADS;++lid) {
          const unsigned lcg_a=241,lcg_c=59,mod_mask=255;
          unsigned seed=(t_seed[lid]+lid)&mod_mask;
          // The eight original LCG transitions and ordered gather positions.
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[0][lid]=pool[(seed<<3)];
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[1][lid]=pool[(seed<<3)+1];
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[2][lid]=pool[(seed<<3)+2];
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[3][lid]=pool[(seed<<3)+3];
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[4][lid]=pool[(seed<<3)+4];
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[5][lid]=pool[(seed<<3)+5];
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[6][lid]=pool[(seed<<3)+6];
          seed=(mul24(seed,lcg_a)+lcg_c)&mod_mask;gathered[7][lid]=pool[(seed<<3)+7];
        }
        // Preserve ALL-read / ALL-write barrier separation, not lane-at-a-time
        // in-place transformation. Every lane still performs its two transforms.
        for(unsigned lid=0;lid<WALLACE_NUM_THREADS;++lid) {
          Hadamard4x4a(gathered[0][lid],gathered[1][lid],gathered[2][lid],gathered[3][lid]);
          pool[0*WALLACE_NUM_THREADS+lid]=gathered[0][lid];
          pool[1*WALLACE_NUM_THREADS+lid]=gathered[1][lid];
          pool[2*WALLACE_NUM_THREADS+lid]=gathered[2][lid];
          pool[3*WALLACE_NUM_THREADS+lid]=gathered[3][lid];
          Hadamard4x4b(gathered[4][lid],gathered[5][lid],gathered[6][lid],gathered[7][lid]);
          pool[4*WALLACE_NUM_THREADS+lid]=gathered[4][lid];
          pool[5*WALLACE_NUM_THREADS+lid]=gathered[5][lid];
          pool[6*WALLACE_NUM_THREADS+lid]=gathered[6][lid];
          pool[7*WALLACE_NUM_THREADS+lid]=gathered[7][lid];
        }
      }
    }
    for(unsigned lid=0;lid<WALLACE_NUM_THREADS;++lid)
      for(unsigned i=0;i<8;++i)
        globalPool[mul24(WALLACE_POOL_SIZE,gid)+lid+WALLACE_NUM_THREADS*i]=pool[lid+WALLACE_NUM_THREADS*i];
  }
}
