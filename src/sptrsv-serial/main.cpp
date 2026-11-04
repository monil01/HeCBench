#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <limits>
#include <vector>

typedef double value_type;

// The original driver uses the sparsity of a Matrix Market input, mirrors
// symmetric entries, crops to min(m,n), and replaces the lower part by ones.
static bool read_lower_csr(const char *path, int &n, std::vector<int> &row,
                           std::vector<int> &col, std::vector<value_type> &val)
{
  std::ifstream f(path);
  std::string line, banner, object, format, field, symmetry;
  if (!std::getline(f,line)) return false;
  std::istringstream header(line);
  header >> banner >> object >> format >> field >> symmetry;
  if (banner!="%%MatrixMarket" || object!="matrix" || format!="coordinate" ||
      (field!="real" && field!="integer" && field!="pattern")) return false;
  do { if (!std::getline(f,line)) return false; } while(line.empty() || line[0]=='%');
  int m, columns, nnz;
  std::istringstream shape(line);
  if (!(shape>>m>>columns>>nnz) || m<=0 || columns<=0 || nnz<0) return false;
  bool mirror=symmetry=="symmetric" || symmetry=="hermitian";
  if (mirror && m!=columns) return false; // Original mirrored-row storage is square.
  n=std::min(m,columns);
  std::vector<std::vector<int> > lower(n);
  for (int k=0;k<nnz;++k) {
    int i,j; double value=1;
    if (!(f>>i>>j) || (field!="pattern" && !(f>>value))) return false;
    if (i<1 || i>m || j<1 || j>columns) return false;
    --i;--j;
    if(i<n && j<i) lower[i].push_back(j);
    if(mirror && i!=j && j<n && i<j) lower[j].push_back(i);
  }
  row.assign(n+1,0);col.clear();val.clear();
  for(int i=0;i<n;++i) {
    std::sort(lower[i].begin(),lower[i].end());
    for(int j:lower[i]) {col.push_back(j);val.push_back(1.0);}
    col.push_back(i);val.push_back(1.0);
    if(col.size()>size_t(std::numeric_limits<int>::max())) return false;
    row[i+1]=int(col.size());
  }
  return true;
}

static void make_lower_csr(int n, std::vector<int> &row,
                           std::vector<int> &col, std::vector<value_type> &val)
{
  row.assign(n + 1, 0);
  col.clear();
  val.clear();
  for (int i = 0; i < n; ++i) {
    row[i] = (int)col.size();
    int first = i > 3 ? i - 3 : 0;
    for (int j = first; j <= i; ++j) {
      col.push_back(j);
      val.push_back(j == i ? 4.0 + (i % 5) : 0.05 * (1 + ((i + j) % 7)));
    }
  }
  row[n] = (int)col.size();
}

static void matvec_lower(int n, const std::vector<int> &row,
                         const std::vector<int> &col,
                         const std::vector<value_type> &val,
                         const std::vector<value_type> &x,
                         std::vector<value_type> &b)
{
  b.assign(n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int p = row[i]; p < row[i + 1]; ++p) b[i] += val[p] * x[col[p]];
  }
}

static void sptrsv_serial(int n, const std::vector<int> &row,
                          const std::vector<int> &col,
                          const std::vector<value_type> &val,
                          const std::vector<value_type> &b,
                          std::vector<value_type> &x)
{
  x.assign(n, 0.0);
  for (int i = 0; i < n; ++i) {
    value_type sum = b[i];
    value_type diag = 1.0;
    for (int p = row[i]; p < row[i + 1]; ++p) {
      if (col[p] == i) diag = val[p];
      else sum -= val[p] * x[col[p]];
    }
    x[i] = sum / diag;
  }
}

int main(int argc, char **argv)
{
  bool synthetic=argc>=2 && std::string(argv[1])=="--synthetic";
  if ((!synthetic && argc!=3) || (synthetic && argc!=3 && argc!=4)) {
    std::printf("Usage: %s <example.mtx> <repeat>\n"
                "Extension: %s --synthetic <repeat> [matrix_size]\n", argv[0],argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[2]);
  int n=synthetic?(argc==4?std::atoi(argv[3]):2048):0;
  if (repeat <= 0 || (synthetic && n <= 0)) return 1;

  std::vector<int> row, col;
  std::vector<value_type> val;
  if(synthetic) make_lower_csr(n,row,col,val);
  else {
    if(!read_lower_csr(argv[1],n,row,col,val)) {
      std::fprintf(stderr,"Cannot read supported Matrix Market input: %s\n",argv[1]);
      return 1;
    }
    if(n<=1) return 0; // Preserve original driver's non-workload early return.
  }
  std::vector<value_type> x_ref(n), b, x;
  for (int i = 0; i < n; ++i) x_ref[i] = synthetic?1.0 + (i % 17) * 0.125:1.0;
  matvec_lower(n, row, col, val, x_ref, b);

  int warmup=synthetic?0:1;
  long long time=0;
  for (int r=-warmup;r<repeat;++r) {
    auto start = std::chrono::steady_clock::now();
    sptrsv_serial(n, row, col, val, b, x);
    auto end = std::chrono::steady_clock::now();
    if(r>=0) time+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  }
  std::printf("Average kernel execution time: %f (us)\n", (time * 1e-3) / repeat);

  double ref = 0.0, res = 0.0;
  for (int i = 0; i < n; ++i) {
    ref += std::fabs(x_ref[i]);
    res += std::fabs(x[i] - x_ref[i]);
  }
  res = ref == 0.0 ? res : res / ref;
  std::printf("|x-xref|/|xref| = %8.2e\n", res);
  std::printf("%s\n", res < 1e-10 ? "PASS" : "FAIL");
  return res < 1e-10 ? 0 : 2;
}
