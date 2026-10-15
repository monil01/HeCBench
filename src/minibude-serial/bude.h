#pragma once

#include <cstdint>
#include <string>
#include <iomanip>
#include <cstddef>
// Modified for plain serial execution; original source license in LICENSE.txt.



#ifndef DEFAULT_PPWI
#define DEFAULT_PPWI 1
#endif
#ifndef DEFAULT_WGSIZE
#define DEFAULT_WGSIZE 4
#endif

#ifndef NUM_TD_PER_THREAD
#define NUM_TD_PER_THREAD DEFAULT_PPWI
#endif

#define DEFAULT_ITERS  8
#define DEFAULT_NPOSES 65536
#define REF_NPOSES     65536

#define DATA_DIR          "data/bm1"
#define FILE_LIGAND       "/ligand.in"
#define FILE_PROTEIN      "/protein.in"
#define FILE_FORCEFIELD   "/forcefield.in"
#define FILE_POSES        "/poses.in"
#define FILE_REF_ENERGIES "/ref_energies.out"

struct __attribute__((__packed__)) Atom {
  float x, y, z;
  int32_t type;
};

struct __attribute__((__packed__)) FFParams {
  int32_t hbtype;
  float radius;
  float hphb;
  float elsc;
};

struct __attribute__((__packed__)) float4 {
  float x;
  float y;
  float z;
  float w;
};

struct __attribute__((__packed__)) float3 {
  float x;
  float y;
  float z;
};

static_assert(sizeof(Atom)==16&&sizeof(FFParams)==16&&sizeof(float)==4,
              "Original MiniBUDE binary FP32/int32 layout required");
static_assert(NUM_TD_PER_THREAD>0,"Positive poses per logical lane required");

void fasten_main(size_t teams,int block,size_t ntypes,size_t nposes,
 size_t natlig,size_t natpro,const Atom *protein,const Atom *ligand,
 const float *t0,const float *t1,const float *t2,const float *t3,
 const float *t4,const float *t5,const FFParams *forcefield,float *energies);

