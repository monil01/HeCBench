//////////////////////////////////////////////////////////////////////////////
//// Copyright (c) 2021, Lawrence Livermore National Security, LLC and SW4CK
//// project contributors. See the COPYRIGHT file for details.
////
//// SPDX-License-Identifier: GPL-2.0-only
////////////////////////////////////////////////////////////////////////////////

#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <vector>
#include <tuple>
#include <chrono>
#include <limits>
#include <cmath>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <new>
#include <stdexcept>

#include "utils.h"
#include "utils.cpp"

// Own every parsed allocation, including when an input guard throws.
struct InputData {
  std::map<std::string, Sarray*> arrays[2];
  int onesided[2][14] = {};
  ~InputData() {
    for (auto& dataset : arrays)
      for (auto& entry : dataset) delete entry.second;
  }
};

int main(int argc, char* argv[]) try {
  if (argc != 3) {
    std::cout << "Usage: " << argv[0] << " <path to file> <repeat>\n";
    return 1;
  }

  // Open an input data file
  std::ifstream iff;
  iff.open(argv[1]);
  if (!iff) throw std::runtime_error("Cannot open input file");

  // Repeat the execution of kernels 
  char* end = nullptr;
  errno = 0;
  const long parsed_repeat = std::strtol(argv[2], &end, 10);
  if (errno || end == argv[2] || *end || parsed_repeat < 1 || parsed_repeat > INT_MAX)
    throw std::runtime_error("Repeat must be a positive integer");
  const int repeat = int(parsed_repeat);

  // At most 10 input datasets
  InputData input;
  auto& arrays = input.arrays;
  auto& onesided = input.onesided;
  std::string line;
  int lc = 0;
  std::cout << "Reading from file " << argv[1] << "\n";
  while (std::getline(iff, line)) {
    std::istringstream iss(line);
    const int N = 16;
    if (lc >= 2 * N) throw std::runtime_error("Expected exactly two datasets");
    int* optr = onesided[lc / N];
    if ((lc % N) == 0) {
      if (!(iss >> optr[0] >> optr[1] >> optr[2] >> optr[3] >> optr[4] >>
            optr[5] >> optr[6] >> optr[7] >> optr[8] >> optr[9] >> optr[10] >>
            optr[11] >> optr[12] >> optr[13])) {
        std::cerr << "Error reading data on line " << lc + 1 << "\n";
        throw std::runtime_error("Invalid dataset header");
      }
      for (int flag = 0; flag < 6; ++flag)
        if (optr[flag] != 0 && optr[flag] != 1)
          throw std::runtime_error("Invalid boundary flag");
      // These are the original SW4CK halo/physical-z conventions. Check them
      // before any int-valued kernel index/range arithmetic or allocation.
      const int64_t nx = int64_t(optr[7]) - optr[6] + 1;
      const int64_t ny = int64_t(optr[9]) - optr[8] + 1;
      const int64_t nz = int64_t(optr[11]) - optr[10] + 1;
      if (optr[6] != -2 || optr[8] != -2 || optr[10] != -2 ||
          nx < 5 || ny < 5 || nz < 18 || nx > INT_MAX || ny > INT_MAX ||
          nz > INT_MAX || nx > INT_MAX / ny ||
          nx * ny > INT_MAX / nz / 4 || optr[12] < 12 ||
          int64_t(optr[12]) + 3 != optr[11])
        throw std::runtime_error("Invalid grid/halo extent");
    } else {
      Sarray* s = new Sarray();
      auto name = s->fill(iss);
      if (name == "Break") {
        delete s;
        std::cerr << "Error reading Sarray data on line " << lc + 1 << "\n";
        throw std::runtime_error("Invalid Sarray metadata");
      } else {
        const int expected_nc = name == "mMetric" ? 4 :
          ((name == "a_U" || name == "a_Uacc" || name.find("a_AlphaVE_") == 0) ? 3 : 1);
        const bool known = name == "a_U" || name == "a_Uacc" || name == "a_Mu" ||
          name == "a_Lambda" || name == "mMetric" || name == "mJ" ||
          name == "a_AlphaVE_0" || name == "a_AlphaVE_1" || name == "a_AlphaVE_2" ||
          name == "mMuVE_0" || name == "mMuVE_1" || name == "mMuVE_2" ||
          name == "mLambdaVE_0" || name == "mLambdaVE_1" || name == "mLambdaVE_2";
        if (!known || arrays[lc / N].count(name) || s->m_nc != expected_nc ||
            s->m_ib != optr[6] || s->m_ie != optr[7] ||
            s->m_jb != optr[8] || s->m_je != optr[9] ||
            s->m_kb != optr[10] || s->m_ke != optr[11]) {
          delete s;
          throw std::runtime_error("Duplicate, unknown, or incompatible field");
        }
        arrays[lc / N][name] = s;
      }
    }
    std::string extra;
    if (iss >> extra) throw std::runtime_error("Unexpected trailing input field");
    lc++;
  } // while
  if (iff.bad() || lc != 32) throw std::runtime_error("Expected two complete datasets");

#ifdef VERBOSE
  std::cout << "\nCurrent state of map array\n";
#endif
  for (int i = 0; i < 2; i++)
    for (auto const& x : arrays[i]) {
#ifdef VERBOSE
      std::cout << x.first << " " << x.second->g << " " << x.second->m_npts
        << "\n";
#endif
      x.second->init();
    }

  //
  // Allocate device memory explictly
  //
  int cof_size = (6 + 384 + 24 + 48 + 6 + 384 + 6 + 6);
  std::vector<float_sw4> coefficients(cof_size);
  float_sw4 *cof_ptr = coefficients.data();
  for (int i = 0; i < cof_size; i++) cof_ptr[i] = i / 1000.0;


  /* obtain memory offsets
  float_sw4 *d_sbop = cof_ptr;
  float_sw4 *d_acof = sbop + 6;
  float_sw4 *d_bop = acof + 384;
  float_sw4 *d_bope = bop + 24;
  float_sw4 *d_ghcof = bope + 48;
  float_sw4 *d_acof_no_gp = ghcof + 6;
  float_sw4 *d_ghcof_no_gp = acof_no_gp + 384;
*/

  // Expected norm values after executing five kernels for the two input dataset
  float_sw4 exact_norm[2] = {2.2502232733796421194, 202.0512747393526638}; 

  for (int i = 0; i < 2; i++) {
    int* optr = onesided[i];
    float_sw4* alpha_ptr = arrays[i]["a_AlphaVE_0"]->m_data;
    int alpha_size = arrays[i]["a_AlphaVE_0"]->m_nc * 
           arrays[i]["a_AlphaVE_0"]->m_ni * 
           arrays[i]["a_AlphaVE_0"]->m_nj * 
           arrays[i]["a_AlphaVE_0"]->m_nk;

    float_sw4* mua_ptr = arrays[i]["mMuVE_0"]->m_data;
    int mua_size = arrays[i]["mMuVE_0"]->m_nc * 
           arrays[i]["mMuVE_0"]->m_ni * 
           arrays[i]["mMuVE_0"]->m_nj * 
           arrays[i]["mMuVE_0"]->m_nk;

    float_sw4* lambda_ptr = arrays[i]["mLambdaVE_0"]->m_data;
    int lambda_size = arrays[i]["mLambdaVE_0"]->m_nc * 
           arrays[i]["mLambdaVE_0"]->m_ni * 
           arrays[i]["mLambdaVE_0"]->m_nj * 
           arrays[i]["mLambdaVE_0"]->m_nk;

    float_sw4* met_ptr = arrays[i]["mMetric"]->m_data;
    int met_size = arrays[i]["mMetric"]->m_nc * 
           arrays[i]["mMetric"]->m_ni * 
           arrays[i]["mMetric"]->m_nj * 
           arrays[i]["mMetric"]->m_nk;

    float_sw4* jac_ptr = arrays[i]["mJ"]->m_data;
    int jac_size = arrays[i]["mJ"]->m_nc * 
           arrays[i]["mJ"]->m_ni * 
           arrays[i]["mJ"]->m_nj * 
           arrays[i]["mJ"]->m_nk;

    float_sw4* uacc_ptr = arrays[i]["a_Uacc"]->m_data;
    // will initialize uacc content for each kernel run
    int uacc_size = arrays[i]["a_Uacc"]->m_nc * 
                    arrays[i]["a_Uacc"]->m_ni * 
                    arrays[i]["a_Uacc"]->m_nj * 
                    arrays[i]["a_Uacc"]->m_nk;

    int* onesided_ptr = optr;
    int nkg = optr[12];
    char op = '-';

    int sg_str_size = (optr[7] - optr[6] + optr[9] - optr[8] + 2);
    std::vector<float_sw4> stretching(sg_str_size);
    float_sw4* sg_str = stretching.data();
    for (int n = 0; n < sg_str_size; n++) sg_str[n] = n / 1000.0; 

    //float_sw4* d_sg_str_y = d_sg_str_x + optr[7] - optr[6] + 1;

    // execute kernel (need to reset device uacc content for result verification)
    {
      double time = 0.0;

      // Original target update copied the unchanged host field to the device
      // before EVERY repetition, outside timing. A serial call needs that copy.
      const std::vector<float_sw4> initial_uacc(uacc_ptr, uacc_ptr + uacc_size);
      for (int p = 0; p < repeat; p++) {
        std::memcpy(uacc_ptr, initial_uacc.data(), size_t(uacc_size) * sizeof(float_sw4));
        auto start = std::chrono::high_resolution_clock::now();

        curvilinear4sg_ci(optr[6], optr[7], optr[8], optr[9], optr[10], optr[11],
            alpha_ptr, mua_ptr, lambda_ptr, met_ptr, jac_ptr,
            uacc_ptr, onesided_ptr, cof_ptr, sg_str, nkg, op);

        auto end = std::chrono::high_resolution_clock::now();
        time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      }

      std::cout << "\nAverage execution time of sw4ck kernels: "
                << (time * 1e-6f) / repeat << " milliseconds\n\n";

    }

    // Display the norms in hex and decimal formats before verification
    float_sw4 norm = arrays[i]["a_Uacc"]->norm();
    float_sw4 err = (norm - exact_norm[i]) / exact_norm[i] * 100;
    std::cout << "Error = " << err << " %\n";

  }

  return 0;
} catch (const std::exception& error) {
  std::cerr << "Error: " << error.what() << '\n';
  return 1;
}
