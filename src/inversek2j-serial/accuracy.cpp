// Execute the unmodified source's CPU body and native host code using g++
// without OpenMP flags. The reference pragmas are ignored, never offloaded.
#include <sstream>
#include <iomanip>
#define main inversek_serial_main
#define invkin_cpu inversek_serial_cpu
#include "main.cpp"
#undef invkin_cpu
#undef main
#define main inversek_original_main
#define invkin_cpu inversek_original_cpu
#include "../inversek2j-omp/main.cpp"
#undef invkin_cpu
#undef main
#include <vector>
#include <cstring>

static std::string canonical(const std::string& text) {
  std::istringstream input(text);
  std::string line,result;
  while (std::getline(input,line)) {
    if (line.find("Average kernel execution time")==0 || line.find("# Completed iterations")==0) continue;
    result+=line+'\n';
  }
  return result;
}
// Independent static-chain geometry. The source never rotates xData/yData,
// so normalized endpoint vectors point +x at every pivot. Signed angular
// difference comes from atan2; three full cumulative sweeps reach this
// symbolic expression. This oracle does not call either source solver.
static void geometry(float x, float y, double* expected) {
  const double degrees=180./3.141592653589793238462643383279502884;
  double a[3];
  for (int pivot=0; pivot<3; ++pivot) {
    const double dx=double(x)-pivot, dy=y;
    if (!std::isfinite(x) || !std::isfinite(y)) a[pivot]=NAN;
    else if (dx==0. && dy==0.) a[pivot]=0.;
    else {
      a[pivot]=std::atan2(std::fabs(dy),dx)*degrees;
      if (a[pivot]>30.) a[pivot]=30.;
      if (dy<0.) a[pivot]=-a[pivot];
    }
  }
  expected[0]=a[0];
  expected[1]=a[1]+2*a[0];
  expected[2]=a[2]+3*a[1]+6*a[0];
}
static bool known_geometry() {
  const float x[]={3,100,0,0,-3,1,2,3,0,1,2,-3};
  const float y[]={0,0,3,-3,0,1,2,1,0,0,0,-0.f};
  const float literal[][3]={{0,0,0},{0,0,0},{30,90,300},{-30,-90,-300},
    {30,90,300},{30,90,300},{30,90,300},
    {18.4349488f,63.4349488f,220.304853f},{0,30,120},{0,0,30},{0,0,0},{30,90,300}};
  std::vector<float> xx(x,x+12), yy(y,y+12), result(36), original(36);
  inversek_serial_cpu(xx.data(),yy.data(),result.data(),12);
  inversek_original_cpu(xx.data(),yy.data(),original.data(),12);
  bool ok=true;
  size_t original_nonfinite=0;
  for (int i=0; i<12; ++i) for (int j=0; j<3; ++j) {
    const float got=result[i*3+j], want=literal[i][j];
    if (!std::isfinite(original[i*3+j])) ++original_nonfinite;
    if (!std::isfinite(got) || std::fabs(double(got)-double(want))>1e-3) ok=false;
  }
  std::cout << "Known static-chain geometry/sign/clamp/authorized exact-pivot-zero cases " << (ok ? "PASS" : "FAIL")
            << "; original undefined NaN diagnostics = " << original_nonfinite << '\n';
  return ok;
}
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  bool ok=known_geometry();
  std::ifstream input(argv[1]);
  int count=0;
  if (!(input>>count) || count<=0) return 2;
  std::vector<float> x(count),y(count),actual(size_t(count)*3),source(actual.size());
  for (int i=0; i<count; ++i) if (!(input>>x[i]>>y[i])) return 2;
  inversek_serial_cpu(x.data(),y.data(),actual.data(),count);
  inversek_original_cpu(x.data(),y.data(),source.data(),count);
  size_t exact_mismatch=0, math_mismatch=0, nonfinite=0, nonfinite_expected=0;
  double worst=0.;
  for (int i=0; i<count; ++i) {
    double expected[3];
    geometry(x[i],y[i],expected);
    for (int j=0; j<3; ++j) {
      const size_t index=size_t(i)*3+j;
      if (std::memcmp(&actual[index],&source[index],sizeof(float))!=0 &&
          !(std::isnan(actual[index]) && std::isnan(source[index]))) ++exact_mismatch;
      const bool actual_finite=std::isfinite(actual[index]);
      const bool expected_finite=std::isfinite(expected[j]);
      if (!actual_finite) ++nonfinite;
      if (!expected_finite) ++nonfinite_expected;
      if (!actual_finite || !expected_finite) continue;
      const double error=std::fabs(actual[index]-expected[j]);
      if (error>worst) worst=error;
      if (error>1e-3) {
        if (math_mismatch<3) std::cout << std::setprecision(12) << "Geometry diagnostic row=" << i << " joint=" << j
          << " input=" << x[i] << ',' << y[i] << " FP32=" << actual[index] << " math=" << expected[j]
          << " abs_error=" << error << " source_bound=0.001\n";
        ++math_mismatch;
      }
    }
  }
  // Original sqrt/acos bit differences are retained diagnostics.
  // Finite independent geometry at the unchanged absolute bound is required.
  ok=ok && math_mismatch==0 && nonfinite==0 && nonfinite_expected==0;
  std::cout << "Actual unmodified OMP-source CPU versus serial CPU: " << count << " points / " << actual.size()
            << " angles; bit/classification mismatches=" << exact_mismatch << '\n';
  std::cout << "Independent atan2 geometry diagnostic: max abs error=" << worst << "; source1e-3 failures="
            << math_mismatch << "; nonfinite=" << nonfinite << "; undefined geometry=" << nonfinite_expected
            << " (FP32 production; unchanged absolute0.001)\n";
  // Explicit near-axis float normalization/acos cancellation diagnostic.
  float near_x=10.f,near_y=.001f,near_actual[3];
  double near_expected[3];
  inversek_serial_cpu(&near_x,&near_y,near_actual,1);
  geometry(near_x,near_y,near_expected);
  std::cout << "Near-axis diagnostic FP32=" << near_actual[0] << " math=" << near_expected[0]
            << " abs_error=" << std::fabs(near_actual[0]-near_expected[0]) << '\n';
  // Stable evaluation must fix this nonsingular witness. The user-selected
  // exact-pivot zero policy is checked above; nonfinite native outputs fail.
  if (!std::isfinite(near_actual[0]) ||
      std::fabs(double(near_actual[0])-near_expected[0])>1e-3) ok=false;
  std::ostringstream serial_stdout,source_stdout;
  char one[]="1", program[]="invkin";
  char* native_args[]={program,argv[1],one};
  std::streambuf* saved=std::cout.rdbuf(serial_stdout.rdbuf());
  const int serial_rc=inversek_serial_main(3,native_args);
  std::cout.rdbuf(source_stdout.rdbuf());
  const int source_rc=inversek_original_main(3,native_args);
  std::cout.rdbuf(saved);
  const bool stdout_match=canonical(serial_stdout.str())==canonical(source_stdout.str());
  std::cout << "Supplemental native full-dataset1-repeat vs actual source-host entrypoint: canonical stdout "
            << (stdout_match ? "MATCH" : "MISMATCH") << ", exits=" << serial_rc << '/' << source_rc << '\n';
  // Old original stdout/exit remain diagnostic, including its NaN blind spot.
  ok=serial_rc==0 && ok;
  std::cout << (ok ? "ACCURACY PASS\n" : "ACCURACY FAIL\n");
  return ok ? 0 : 1;
}
