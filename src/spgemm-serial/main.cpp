/*
 * Copyright 1993-2022 NVIDIA Corporation.  All rights reserved.
 *
 * NOTICE TO LICENSEE:
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 *
 * These Licensed Deliverables contained herein is PROPRIETARY and
 * CONFIDENTIAL to NVIDIA and is being provided under the terms and
 * conditions of a form of NVIDIA software license agreement by and
 * between NVIDIA and Licensee ("License Agreement") or electronically
 * accepted by Licensee.  Notwithstanding any terms or conditions to
 * the contrary in the License Agreement, reproduction or disclosure
 * of the Licensed Deliverables to any third party without the express
 * written consent of NVIDIA is prohibited.
 *
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
 * SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
 * PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
 * NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
 * DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THESE LICENSED DELIVERABLES.
 *
 * U.S. Government End Users.  These Licensed Deliverables are a
 * "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
 * 1995), consisting of "commercial computer software" and "commercial
 * computer software documentation" as such terms are used in 48
 * C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
 * only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
 * 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
 * U.S. Government End Users acquire the Licensed Deliverables with
 * only those rights set forth herein.
 *
 * Any use of the Licensed Deliverables in individual and commercial
 * software must include, in the user documentation and internal
 * comments to the code, the above Disclaimer and U.S. Government End
 * Users Notice.
 */
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "utils.h"

static int parse(const char* s, bool zero = false) {
  errno = 0; char* end;
  const long value = std::strtol(s, &end, 10);
  if (errno || end == s || *end || value < (zero ? 0 : 1) || value > 2147483647L)
    throw std::runtime_error("Invalid integer argument");
  return static_cast<int>(value);
}

// COO traversal and CSR row traversal retain increasing-column summation.
// Each invocation computes fresh C because the source beta is zero.
static void multiply(bool csr, int m, int n, const std::vector<int>& row,
                     const std::vector<int>& col, const std::vector<float>& vals,
                     const std::vector<float>& b, std::vector<float>& out) {
  std::fill(out.begin(),out.end(),0.f);
  if (csr) {
    for (int i = 0; i < m; ++i)
      for (int e = row[i]; e < row[i+1]; ++e)
        for (int j = 0; j < n; ++j) out[static_cast<size_t>(i)*n+j] += vals[e]*b[static_cast<size_t>(col[e])*n+j];
  } else {
    for (size_t e = 0; e < vals.size(); ++e)
      for (int j = 0; j < n; ++j) out[static_cast<size_t>(row[e])*n+j] += vals[e]*b[static_cast<size_t>(col[e])*n+j];
  }
}

static bool run(bool csr,int m,int k,int n,int nnz,int repeat,int verify) {
  std::vector<float> a(static_cast<size_t>(m)*k), b(static_cast<size_t>(k)*n);
  std::vector<float> vals(nnz), out(static_cast<size_t>(m)*n);
  std::vector<int> row(csr ? m+1 : nnz),col(nnz);
  init_matrix(a.data(),m,k,nnz);
  if (csr) init_csr(row.data(),vals.data(),col.data(),a.data(),m,k,nnz);
  else init_coo(row.data(),vals.data(),col.data(),a.data(),m,k,nnz);
  init_matrix(b.data(),k,n,k*n);
  const auto start=std::chrono::steady_clock::now();
  for (int r=0;r<repeat;++r) multiply(csr,m,n,row,col,vals,b,out);
  const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/repeat;
  std::printf("Average execution time of SPGEMM (%s) compute: %f (us)\n",csr ? "CSR" : "COO",us);
  // Consume output even when validation disabled to prevent elimination.
  volatile float sink=out.empty() ? 0.f : out.back();
  (void)sink;
  if (verify) {
    std::puts("Computing the reference SPGEMM results..");
    std::vector<float> expected(out.size());
    gemm(a.data(),b.data(),expected.data(),k,m,n);
    bool ok=true;
    for (size_t i=0;i<out.size();++i) if (!std::isfinite(out[i])||std::fabs(out[i]-expected[i])>1e-2f) {
      std::printf("@%zu %f != %f\n",i,out[i],expected[i]);ok=false;break;
    }
    std::puts(ok ? "spgemm_example test PASSED" : "spgemm_example test FAILED: wrong result");
    return ok;
  }
  return true;
}

static bool accuracy() {
  bool ok=true;
  for (bool csr : {false,true}) {
    const int m=3,k=4,n=2;
    std::vector<float> a={1,0,-2,0,0,0,0,0,0,3,0,4};
    std::vector<float> b={1,2,3,4,5,6,7,8},vals(4),out(6);
    std::vector<int> row(csr ? 4 : 4),col(4);
    if(csr) init_csr(row.data(),vals.data(),col.data(),a.data(),m,k,4);
    else init_coo(row.data(),vals.data(),col.data(),a.data(),m,k,4);
    multiply(csr,m,n,row,col,vals,b,out);
    const float expected[]={-9,-10,0,0,37,44};
    for(size_t i=0;i<out.size();++i)ok=(out[i]==expected[i])&&ok;
    multiply(csr,m,n,row,col,vals,b,out);
    for(size_t i=0;i<out.size();++i)ok=(out[i]==expected[i])&&ok;
  }
  std::puts(ok ? "Independent COO/CSR analytical checks PASSED" : "FAILED");
  return ok;
}

int main(int argc,char**argv) {
  try {
    if(argc==2 && std::string(argv[1])=="--check")return accuracy()?0:1;
    if(argc!=7) {
      std::printf("Usage %s <M> <K> <N> <A_nnz> <repeat> <verify>\n",argv[0]);return 1;
    }
    int m=parse(argv[1]),k=parse(argv[2]),n=parse(argv[3]),nnz=parse(argv[4],true);
    int repeat=parse(argv[5]),verify=parse(argv[6],true);
    if(static_cast<long long>(m)*k>2147483647LL || static_cast<long long>(k)*n>2147483647LL ||
       static_cast<long long>(m)*n>2147483647LL || nnz>static_cast<long long>(m)*k)
      throw std::runtime_error("Matrix dimensions/nnz exceed source integer contract");
    const bool coo=run(false,m,k,n,nnz,repeat,verify);
    const bool csr=run(true,m,k,n,nnz,repeat,verify);
    return coo&&csr?0:1;
  } catch(const std::exception&e) {std::fprintf(stderr,"spgemm: %s\n",e.what());return 1;}
}
