// Serial/source and independent integer-permutation verification, 2026-10-15.
// Derived source body retains the LGPLv3 terms in LICENSE and COPYING.GPL3.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <stdexcept>
#include <limits>

static uint64_t checks = 0, quotients = 0;
static void require(bool ok, const char *what) {
  ++checks;
  if (!ok) throw std::runtime_error(what);
}
static bool same(double a, double b) { return memcmp(&a, &b, sizeof(a)) == 0; }

// Independent mixed-radix derivation: input axis1 fastest, output 2,3,4,6,1,5.
// No reciprocal, production stride tables, tile decomposition or kernel calls.
static int math_source(int destination) {
  int digit[6] = {};
  const int sizes[] = {41,13,11,9,76,50};
  const int order[] = {1,2,3,5,0,4};
  for (int p = 0; p < 6; ++p) {
    int axis = order[p];
    digit[axis] = destination % sizes[axis];
    destination /= sizes[axis];
  }
  int source = 0;
  for (int axis = 5; axis >= 0; --axis) source = source * sizes[axis] + digit[axis];
  return source;
}
static int math_destination(int source) {
  int digit[6];
  const int sizes[] = {41,13,11,9,76,50};
  for (int axis = 0; axis < 6; ++axis) {
    digit[axis] = source % sizes[axis]; source /= sizes[axis];
  }
  const int order[] = {1,2,3,5,0,4};
  int destination = 0;
  for (int p = 5; p >= 0; --p) {
    int axis = order[p]; destination = destination * sizes[axis] + digit[axis];
  }
  return destination;
}

static void reciprocal_domains() {
  const float omp_in[] = {float(1.0/9),float(1.0/76),float(1.0/50)};
  const float omp_out[] = {float(1.0/13),float(1.0/11),float(1.0/41)};
  require(memcmp(omp_in,shape_input_r,sizeof(omp_in)) == 0, "OMP input reciprocal bits");
  require(memcmp(omp_out,shape_output_r,sizeof(omp_out)) == 0, "OMP output reciprocal bits");
  for (int which = 0; which < 2; ++which) {
    const int *sizes = which ? shape_output : shape_input;
    const float *recip = which ? shape_output_r : shape_input_r;
    int end = which ? 5863 : 34200;
    for (int n = 0; n < end; ++n) {
      int floating = n, integer = n;
      for (int j = 0; j < 3; ++j) {
        int q = floating * recip[j]; ++quotients;
        require(q == integer / sizes[j], "FP32 quotient domain");
        require(floating-q*sizes[j] == integer%sizes[j], "FP32 remainder domain");
        floating = q; integer /= sizes[j];
      }
      require(floating == 0 && integer == 0, "decomposition residual");
    }
  }
}

// Literal scalar source-CPU replay of the original OMP/CUDA tile body. This
// validates captured actual fields; it never calls the repaired production body.
static uint64_t source_compare(const double *input, const double *output) {
  const int in_shape[] = {9,76,50}, out_shape[] = {13,11,41};
  const float in_r[] = {float(1.0/9),float(1.0/76),float(1.0/50)};
  const float out_r[] = {float(1.0/13),float(1.0/11),float(1.0/41)};
  const int in_stride[] = {143,2638350,1287};
  const int out_stride[] = {1,13,64350}, local_stride[] = {41,533,1};
  uint64_t compared = 0;
  for (int team = 0; team < 34200; ++team) {
    for (int block = team; block < 34200; block += 34200) {
      double tile[5900]; int bases[256];
      for (int lane = 0; lane < 256; ++lane) {
        int it = block, base = 0;
        for (int j = 0; j < 3; ++j) {
          int im = it * in_r[j]; base += in_stride[j]*(it-im*in_shape[j]); it = im;
        }
        bases[lane] = base;
        for (int i = lane; i < 5863; i += 256) tile[i] = input[i+block*5863];
      }
      for (int lane = 0; lane < 256; ++lane) {
        for (int i = lane; i < 5863; i += 256) {
          int it = i, offset = 0, local = 0;
          for (int j = 0; j < 3; ++j) {
            int im = it*out_r[j], tmp = it-im*out_shape[j];
            offset += out_stride[j]*tmp; local += local_stride[j]*tmp; it = im;
          }
          require(same(output[bases[lane]+offset],tile[local]), "actual vs source-CPU tile");
          ++compared;
        }
      }
    }
  }
  return compared;
}

static void fixtures() {
  reciprocal_domains();
  const int end = 2574143; // maximum destination reached by actual block zero +1
  const double sentinel = -987654321.25;
  std::vector<double> input(5902, sentinel), actual(end+2,sentinel), expected(end+2,sentinel);
  for (int i = 0; i < 5863; ++i) input[i+1] = (i%2 ? -1 : 1)*(i+0.125);
  for (int i = 0; i < 5863; ++i) expected[1+math_destination(i)] = input[i+1];
  transpose_block(input.data()+1, actual.data()+1, 0);
  for (int i = 0; i < end+2; ++i)
    require(same(actual[i],expected[i]), "arbitrary-data tile/untouched/guard fixture");
  require(input.front()==sentinel && input.back()==sentinel, "input guards");
  for (int i = 0; i < 5900; ++i)
    require(same(input[i+1],i<5863 ? (i%2 ? -1 : 1)*(i+0.125) : sentinel), "input immutable/padding");
  // Independent explicit unit-axis destinations, not just inverse self-agreement.
  const int source_unit[] = {1,41,533,5863,52767,4010292};
  const int dest_unit[] = {64350,1,13,143,2638350,1287};
  require(math_source(0)==0 && math_destination(0)==0, "origin");
  for (int axis = 0; axis < 6; ++axis) {
    require(math_destination(source_unit[axis])==dest_unit[axis], "unit-axis forward");
    require(math_source(dest_unit[axis])==source_unit[axis], "unit-axis inverse");
  }
  require(math_source(data_size-1)==data_size-1, "last corner");
  for (int i = 0; i < 5863; ++i)
    require(math_source(math_destination(i))==i, "tile exhaustive inverse");
  // Exhaustive small Cartesian box (same six axes/permutation, not a new kernel).
  for(int a=0;a<2;++a) for(int b=0;b<3;++b) for(int c=0;c<2;++c)
  for(int d=0;d<3;++d) for(int e=0;e<2;++e) for(int f=0;f<3;++f) {
    int src=a+41*(b+13*(c+11*(d+9*(e+76*f))));
    int dst=b+13*(c+11*(d+9*(f+50*(a+41*e))));
    require(math_source(dst)==src && math_destination(src)==dst, "exhaustive Cartesian box");
  }
  printf("fixtures PASS checks=%llu quotient_checks=%llu actual_tile_cells=5863 guard_span=%d\n",
         (unsigned long long)checks,(unsigned long long)quotients,end+2);
}
static void read_exact(FILE *f, void *p, size_t bytes) {
  require(fread(p,1,bytes,f)==bytes, "capture truncated");
}
static void validate(const char *path) {
  FILE *f = fopen(path,"rb"); require(f!=nullptr,"capture open");
  uint64_t h[6]; read_exact(f,h,sizeof(h));
  require(h[0]==0x54454e534f525431ULL && h[1]==data_size && h[2]==100 &&
          h[3]==5863 && h[4]==34200 && h[5]==256, "full original shape/repeats/header");
  std::vector<double> input(data_size), output(data_size);
  read_exact(f,input.data(),input.size()*sizeof(double));
  read_exact(f,output.data(),output.size()*sizeof(double));
  for (uint64_t rep = 0; rep < h[2]; ++rep) {
    uint64_t record[3]; read_exact(f,record,sizeof(record));
    require(record[0]==rep && record[1]==data_size && record[2]==0, "actual full-copy bitcompare ledger");
  }
  uint64_t native; read_exact(f,&native,sizeof(native));
  require(native==1 && fgetc(f)==EOF, "native checker/footer/exact file length"); fclose(f);
  reciprocal_domains();
  uint64_t source_cells=source_compare(input.data(),output.data());
  std::vector<unsigned char> seen((data_size+7)/8,0);
  for (int destination = 0; destination < data_size; ++destination) {
    int src=math_source(destination);
    require(src>=0 && src<data_size, "integer source bounds");
    require(math_destination(src)==destination, "integer inverse composition");
    unsigned char mask=1U<<(src&7);
    require(!(seen[src>>3]&mask), "independent bijection duplicate"); seen[src>>3]|=mask;
    require(same(input[destination],double(destination)), "actual input/index FP64 exact");
    require(same(output[destination],input[src]), "actual output vs independent integer6D");
    require(same(output[destination],double(src)), "actual output known-index mathematical value");
  }
  for(int i=0;i<data_size;++i) require((seen[i>>3]>>(i&7))&1,"independent bijection coverage");
  printf("full_accuracy PASS physical_copies=100 cells_per_copy=%d actual_output_cells=%llu "
         "source_cells=%llu independent_cells=%d input_cells=%d quotient_checks=%llu "
         "checks=%llu source_bit_mismatch=0 math_bit_mismatch=0 bijection=exact\n",
         data_size,(unsigned long long)(100ULL*data_size),(unsigned long long)source_cells,
         data_size,data_size,(unsigned long long)quotients,(unsigned long long)checks);
}
int main(int argc,char **argv) {
  try {
    if(argc==2 && !strcmp(argv[1],"--fixtures")) fixtures();
    else if(argc==3 && !strcmp(argv[1],"--validate")) validate(argv[2]);
    else { fprintf(stderr,"Usage: %s --fixtures | --validate ACTUAL_CAPTURE\n",argv[0]); return 1; }
    return 0;
  } catch(const std::exception &e) {
    fprintf(stderr,"accuracy FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 3;
  }
}
