/*
 * GPU-accelerated AIDW interpolation algorithm
 *
 * Implemented with / without CUDA Shared Memory
 *
 * By Dr.Gang Mei
 *
 * Created on 2015.11.06, China University of Geosciences,
 *                        gang.mei@cugb.edu.cn
 * Revised on 2015.12.14, China University of Geosciences,
 *                        gang.mei@cugb.edu.cn
 *
 * Related publications:
 *  1) "Evaluating the Power of GPU Acceleration for IDW Interpolation Algorithm"
 *     http://www.hindawi.com/journals/tswj/2014/171574/
 *  2) "Accelerating Adaptive IDW Interpolation Algorithm on a Single GPU"
 *     http://arxiv.org/abs/1511.02186
 *
 * License: http://creativecommons.org/licenses/by/4.0/
 */

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <chrono>
#include "aidw.h"
#include <cerrno>
#include <climits>
#include <cstring>
#include <exception>
#include <stdexcept>



static int integer(const char *text, bool positive, int limit) {
  char *end = nullptr;
  errno = 0;
  long value = strtol(text,&end,10);
  if (errno || end == text || *end || value < (positive ? 1 : INT_MIN) || value > limit)
    throw std::runtime_error("invalid or out-of-range integer argument");
  return static_cast<int>(value);
}
static void dump_array(FILE *f, const void *p, size_t count, size_t size) {
  if (fwrite(p,size,count,f) != count) throw std::runtime_error("dump write failed");
}
int main(int argc, char *argv[]) {
 try {
  if (argc != 4) {
    printf("Usage: %s <pts> <check> <iterations>\n", argv[0]);
    printf("pts: number of points (unit: 1K)\n");
    printf("check: enable verification when the value is 1\n");
    return 1;
  }

  const int numk = integer(argv[1], true, INT_MAX / 1024); // number of points (unit: 1K)
  const int check = integer(argv[2], false, INT_MAX); // do check for small problem sizes
  const int iterations = integer(argv[3], true, INT_MAX); // repeat kernel execution

  const int dnum = numk * 1024;
  const int inum = dnum;

  // Area of planar region
  const float width = 2000, height = 2000;
  const float area = width * height;

  std::vector<float> dx(dnum), dy(dnum), dz(dnum);
  std::vector<float> avg_dist(dnum);
  std::vector<float> ix(inum), iy(inum), iz(inum);
  std::vector<float> h_iz(inum);

  const char *dump_path = getenv("AIDW_DUMP");
  const bool capture = dump_path && *dump_path;
  std::vector<Trace> rt(capture ? inum : 0), nt(capture ? inum : 0), tt(capture ? inum : 0);
  std::vector<float> warm_naive, warm_tiled, final_naive;
  bool all_ok = true;
  srand(123);
  for(int i = 0; i < dnum; i++)
  {
    dx[i] = rand()/(float)RAND_MAX * 1000;
    dy[i] = rand()/(float)RAND_MAX * 1000;
    dz[i] = rand()/(float)RAND_MAX * 1000;
  }

  for(int i = 0; i < inum; i++)
  {
    ix[i] = rand()/(float)RAND_MAX * 1000;
    iy[i] = rand()/(float)RAND_MAX * 1000;
    iz[i] = 0.f;
  }

  for(int i = 0; i < dnum; i++)
  {
    avg_dist[i] = rand()/(float)RAND_MAX * 3;
  }

  printf("Size = : %d K \n", numk);
  printf("dnum = : %d\ninum = : %d\n", dnum, inum);

  if (check) {
    printf("Verification enabled\n");
    source_reference (dx.data(), dy.data(), dz.data(), dnum, ix.data(),
               iy.data(), h_iz.data(), inum, area, avg_dist.data(), capture ? rt.data() : nullptr);
  } else {
    printf("Verification disabled\n");
  }

  float *d_dx = dx.data();
  float *d_dy = dy.data();
  float *d_dz = dz.data();
  float *d_avg_dist = avg_dist.data();
  float *d_ix = ix.data();
  float *d_iy = iy.data();
  float *d_iz = iz.data();

  {
    // Weighted Interpolate using AIDW
    AIDW_Kernel(d_dx, d_dy, d_dz, dnum, d_ix, d_iy, d_iz, inum, area, d_avg_dist, capture ? nt.data() : nullptr);
    if (capture) warm_naive = iz;

    if (check) {
      bool ok = verify (iz.data(), h_iz.data(), inum, EPS);
      printf("%s\n", ok ? "PASS" : "FAIL");
      all_ok = ok && all_ok;
    }

    AIDW_Kernel_Tiled(d_dx, d_dy, d_dz, dnum, d_ix, d_iy, d_iz, inum, area, d_avg_dist, capture ? tt.data() : nullptr);
    if (capture) warm_tiled = iz;
    if (check) {
      bool ok = verify (iz.data(), h_iz.data(), inum, EPS);
      printf("%s\n", ok ? "PASS" : "FAIL");
      all_ok = ok && all_ok;
    }

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < iterations; i++)
      AIDW_Kernel(d_dx, d_dy, d_dz, dnum, d_ix, d_iy, d_iz, inum, area, d_avg_dist);

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of AIDW_Kernel       %f (s)\n", (time * 1e-9f) / iterations);
    if (capture) final_naive = iz;
    if (check) all_ok = verify(iz.data(),h_iz.data(),inum,EPS) && all_ok;

    start = std::chrono::steady_clock::now();

    for (int i = 0; i < iterations; i++)
      AIDW_Kernel_Tiled(d_dx, d_dy, d_dz, dnum, d_ix, d_iy, d_iz, inum, area, d_avg_dist);

    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of AIDW_Kernel_Tiled %f (s)\n", (time * 1e-9f) / iterations);
  }


  if (check) all_ok = verify(iz.data(),h_iz.data(),inum,EPS) && all_ok;
  if (capture) {
    FILE *f = fopen(dump_path,"wb");
    if (!f) throw std::runtime_error("cannot open AIDW_DUMP");
    int header[5] = {0x41494457,dnum,inum,iterations,check};
    dump_array(f,header,5,sizeof(int));
    dump_array(f,&area,1,sizeof(float));
    const float *fields[] = {dx.data(),dy.data(),dz.data(),ix.data(),iy.data(),
      avg_dist.data(),h_iz.data(),warm_naive.data(),warm_tiled.data(),final_naive.data(),iz.data()};
    for (int k=0;k<11;++k) dump_array(f,fields[k],k<3 || k==5 ? dnum : inum,sizeof(float));
    dump_array(f,rt.data(),inum,sizeof(Trace));
    dump_array(f,nt.data(),inum,sizeof(Trace));
    dump_array(f,tt.data(),inum,sizeof(Trace));
    if (fclose(f)) throw std::runtime_error("dump close failed");
  }
  return all_ok ? 0 : 2;
 } catch (const std::exception &e) {
   fprintf(stderr,"AIDW error: %s\n",e.what());
   return 1;
 }
}
