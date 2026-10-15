// Separate validation: original source semantics + independent fixed-width MT,
// exact GCC13 distribution mapping, exhaustive sparse-coordinate mathematics.
#define main nonzero_benchmark_main
#include "main.cpp"
#undef main
#include <cmath>
#include <string>

static uint64_t checks=0,failures=0;
static void require(bool good,const char* label,uint64_t i=0)
{
  ++checks;
  if(!good) { if(failures<12) std::fprintf(stderr,"FAIL %s index=%llu\n",label,(unsigned long long)i); ++failures; }
}
struct IndependentMT {
  uint32_t state[624];
  unsigned position=624;
  uint64_t words=0,rejected=0;
  explicit IndependentMT(uint32_t seed) {
    state[0]=seed;
    for(unsigned i=1;i<624;++i) state[i]=1812433253U*(state[i-1]^(state[i-1]>>30))+i;
  }
  uint32_t next() {
    if(position==624) {
      for(unsigned i=0;i<624;++i) {
        uint32_t combined=(state[i]&0x80000000U)|(state[(i+1)%624]&0x7fffffffU);
        state[i]=state[(i+397)%624]^(combined>>1)^((combined&1)?0x9908b0dfU:0);
      }
      position=0;
    }
    uint32_t x=state[position++];
    x^=x>>11; x^=(x<<7)&0x9d2c5680U; x^=(x<<15)&0xefc60000U; x^=x>>18;
    ++words;
    return x;
  }
  int sample() {
    uint64_t product;
    do { product=uint64_t(next())*3; if(uint32_t(product)<1) ++rejected; } while(uint32_t(product)<1);
    return int(product>>32)-1;
  }
};
static void fixtures()
{
  const uint32_t known[]={3499211612U,581869302U,3890346734U,3586334585U};
  IndependentMT published(5489);
  for(uint32_t value:known) require(published.next()==value,"known MT5489 raw vector");
  for(uint32_t seed:{0U,1U,19937U,5489U,0xffffffffU}) {
    IndependentMT independent(seed); std::mt19937 original(seed);
    for(unsigned i=0;i<10000;++i) require(independent.next()==original(),"source raw MT vs fixed recurrence",i);
    IndependentMT mapped(seed); std::mt19937 source(seed); std::uniform_int_distribution<> dist(-1,1);
    for(unsigned i=0;i<10000;++i) require(mapped.sample()==dist(source),"source distribution vs independent map",i);
  }
  const uint32_t words[]={0,1,1431655765U,1431655766U,2863311530U,2863311531U,0xffffffffU};
  const int expected[]={-2,-1,-1,0,0,1,1};
  for(unsigned i=0;i<7;++i) {
    uint64_t p=uint64_t(words[i])*3;
    int result=uint32_t(p)<1?-2:int(p>>32)-1;
    require(result==expected[i],"Lemire exact rejection/threshold boundary",i);
  }
  // Exhaust all 3x3 zero/nonzero support masks. Selected flat is a source
  // counting-iterator sequence; original write_indices is checked independently
  // against row/column enumeration, including all-zero and guard lanes.
  uint64_t masks=0,guard_cases=0;
  for(int rows:{1,2,3}) for(int cols:{1,2,3}) {
    int items=rows*cols;
    for(unsigned mask=0;mask<(1U<<items);++mask) {
      std::vector<int64_t> flat;
      for(int i=0;i<items;++i) if(mask&(1U<<i)) flat.push_back(i);
      int64_t z=flat.size();
      std::vector<int64_t> storage(2*z+2,0x12345678);
      for(int64_t j=0;j<z;++j) storage[j+1]=flat[j];
      TensorDims<int64_t> dims={{rows,cols}};
      write_indices<int64_t>(storage.data()+1,dims,2,z);
      int64_t cursor=0,zeros=0;
      for(int r=0;r<rows;++r) for(int c=0;c<cols;++c) {
        if(mask&(1U<<(r*cols+c))) {
          require(storage[1+cursor]==r && storage[1+z+cursor]==c,"exhaustive row-col stencil",cursor);
          ++cursor;
        } else ++zeros;
      }
      require(cursor+zeros==items && cursor==z,"support conservation");
      require(storage.front()==0x12345678 && storage.back()==0x12345678,"exhaustive guard lanes");
      ++masks;
    }
  }
  for(int64_t z:{0,1,255,256,257,511,512,513}) {
    std::vector<int64_t> buffer(2*z+2,-999);
    for(int64_t i=0;i<z;++i) buffer[1+i]=i;
    TensorDims<int64_t> dims={{17,31}};
    write_indices<int64_t>(buffer.data()+1,dims,2,z);
    for(int64_t i=0;i<z;++i) require(buffer[1+i]==i/31 && buffer[1+z+i]==i%31,"256lane boundary",i);
    require(buffer.front()==-999 && buffer.back()==-999,"256lane allocation guards");
    ++guard_cases;
  }
  TensorDims<int64_t> dims1={{17,1}};
  int64_t one_dimension[]={0,1,16};
  write_indices<int64_t>(one_dimension,dims1,1,int64_t(3));
  require(one_dimension[0]==0 && one_dimension[1]==1 && one_dimension[2]==16,"source ndim1 branch");
  for(int value:{-1,0,1}) {
    bool expected_nonzero=value!=0;
    require(NonZero<int8_t>()(int8_t(value))==expected_nonzero,"I8 predicate");
    require(NonZero<int16_t>()(int16_t(value))==expected_nonzero,"I16 predicate");
    require(NonZero<int32_t>()(int32_t(value))==expected_nonzero,"I32 predicate");
    require(NonZero<float>()(float(value))==expected_nonzero,"FP32 predicate");
    require(NonZero<double>()(double(value))==expected_nonzero,"FP64 predicate");
  }
  for(double value:{0.0,-0.0,std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN(),1e-300}) {
    require(NonZero<double>()(value)==(value!=0.0),"double signedzero/NaN/inf/tiny predicate");
  }
  for(float value:{0.0f,-0.0f,INFINITY,-INFINITY,std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::denorm_min()}) {
    require(NonZero<float>()(value)==(value!=0.0f),"float signedzero/NaN/inf/subnormal predicate");
  }
  printf("fixtures independent_MT_seeds=5 raw_and_distribution_draws=100000 support_masks=%llu logical256_guard_cases=%llu all5predicates=true known_MT5489=true rejection_boundaries=true\n",
    (unsigned long long)masks,(unsigned long long)guard_cases);
}
struct Row {
  int group,type,iteration,stage,rows,cols,repeats;
  long long items,count,aux;
  unsigned long long checked,mismatches;
};
static bool row(FILE* f,Row& r)
{
  int n=std::fscanf(f,"%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%llu,%llu\n",
    &r.group,&r.type,&r.iteration,&r.stage,&r.rows,&r.cols,&r.repeats,
    &r.items,&r.count,&r.aux,&r.checked,&r.mismatches);
  if(n==EOF) return false;
  if(n!=12) { std::fprintf(stderr,"Malformed stage ledger\n"); std::exit(2); }
  return true;
}
static std::string path(const std::string& directory,const char* kind,int iteration)
{
  char suffix[64]; std::snprintf(suffix,sizeof(suffix),"/%s_%03d.bin",kind,iteration);
  return directory+suffix;
}
static std::vector<int8_t> read_input(const std::string& name,int64_t items)
{
  std::vector<int8_t> data(items);
  FILE* f=std::fopen(name.c_str(),"rb");
  if(!f) { std::perror(name.c_str()); std::exit(2); }
  bool good=std::fread(data.data(),1,items,f)==size_t(items) && std::fgetc(f)==EOF;
  int closed=std::fclose(f);
  if(!good || closed) { std::fprintf(stderr,"Wrong input capture shape\n"); std::exit(2); }
  return data;
}
static std::vector<int64_t> read_flat(const std::string& name,int64_t count)
{
  std::vector<int64_t> data(count);
  FILE* f=std::fopen(name.c_str(),"rb");
  if(!f) { std::perror(name.c_str()); std::exit(2); }
  bool good=std::fread(data.data(),sizeof(int64_t),count,f)==size_t(count) && std::fgetc(f)==EOF;
  int closed=std::fclose(f);
  if(!good || closed) { std::fprintf(stderr,"Wrong selected-flat capture shape\n"); std::exit(2); }
  return data;
}
static void actual(const std::string& directory,bool full)
{
  FILE* ledger=std::fopen((directory+"/stages.csv").c_str(),"r");
  if(!ledger) { std::perror("stages.csv"); std::exit(2); }
  char header[256];
  if(!std::fgets(header,sizeof(header),ledger)) { std::fprintf(stderr,"Missing ledger header\n"); std::exit(2); }
  require(std::strcmp(header,"group,type,iteration,stage,rows,cols,repeats,items,count,aux,checked,mismatches\n")==0,"exact ledger schema");
  long start=std::ftell(ledger);
  Row first;
  if(!row(ledger,first)) { std::fprintf(stderr,"Missing actual records\n"); std::exit(2); }
  int rows=first.rows,cols=first.cols,repeats=first.repeats;
  int64_t items=int64_t(rows)*cols;
  if(rows<1 || cols<1 || repeats<1 || items>INT_MAX || (full && (rows!=2048 || cols!=2048 || repeats!=100))) {
    std::fprintf(stderr,"Capture is not the requested original shape/repeats\n"); std::exit(2);
  }
  std::fseek(ledger,start,SEEK_SET);
  IndependentMT independent(19937);
  std::mt19937 source(19937);
  std::uniform_int_distribution<> distribution(-1,1);
  std::vector<int64_t> counts(repeats);
  uint64_t canonical_bytes=0,sum_counts=0,canonical_checks_before=checks;
  for(int iteration=0;iteration<repeats;++iteration) {
    auto input=read_input(path(directory,"input",iteration),items);
    // Source redraw loop matters for tiny/all-zero RNG trials as well as full data.
    std::vector<int8_t> source_input(items),independent_input(items);
    int64_t source_count=0,independent_count=0;
    do {
      source_count=0;
      for(int64_t i=0;i<items;++i) { source_input[i]=int8_t(distribution(source)); source_count+=(source_input[i]!=0); }
    } while(source_count==0);
    do {
      independent_count=0;
      for(int64_t i=0;i<items;++i) { independent_input[i]=int8_t(independent.sample()); independent_count+=(independent_input[i]!=0); }
    } while(independent_count==0);
    int64_t actual_count=0;
    for(int64_t i=0;i<items;++i) {
      require(input[i]==source_input[i],"ALL actual input vs source MT/distribution",i);
      require(input[i]==independent_input[i],"ALL actual input vs independent MT/Lemire",i);
      actual_count+=(input[i]!=0);
    }
    require(actual_count==source_count && actual_count==independent_count,"three independent counts",iteration);
    counts[iteration]=actual_count;
    sum_counts+=actual_count;
    auto flat=read_flat(path(directory,"flat",iteration),actual_count);
    std::vector<int64_t> source_coordinates(2*actual_count);
    std::memcpy(source_coordinates.data(),flat.data(),actual_count*sizeof(int64_t));
    TensorDims<int64_t> dims={{rows,cols}};
    write_indices<int64_t>(source_coordinates.data(),dims,2,actual_count);
    int64_t cursor=0,zeros=0;
    for(int r=0;r<rows;++r) for(int c=0;c<cols;++c) {
      int64_t i=int64_t(r)*cols+c;
      if(input[i]!=0) {
        require(cursor<actual_count && flat[cursor]==i,"stable flagged prefix vs independent sparse row-col enumeration",i);
        require(source_coordinates[cursor]==r && source_coordinates[actual_count+cursor]==c,"source coordinate/body vs independent sparse coordinates",i);
        ++cursor;
      } else ++zeros;
    }
    require(cursor==actual_count && cursor+zeros==items,"complete support conservation",iteration);
    canonical_bytes+=items+actual_count*sizeof(int64_t);
    if((iteration+1)%10==0) { printf("actual progress canonical_iterations=%d/%d\n",iteration+1,repeats); std::fflush(stdout); }
  }
  uint64_t input_checked=0,flat_checked=0,coordinates_checked=0,records=0;
  for(int group=0;group<2;++group) for(int type=0;type<5;++type)
  for(int iteration=0;iteration<repeats;++iteration) for(int stage=0;stage<3;++stage) {
    Row receipt;
    if(!row(ledger,receipt)) { std::fprintf(stderr,"Missing actual stage receipts\n"); std::exit(2); }
    int64_t count=counts[iteration];
    uint64_t values=stage==0?uint64_t(items):(stage==1?uint64_t(count):uint64_t(2*count));
    require(receipt.group==group && receipt.type==type && receipt.iteration==iteration && receipt.stage==stage,"EVERY actual stage ownership/order",records);
    require(receipt.rows==rows && receipt.cols==cols && receipt.repeats==repeats && receipt.items==items,"EVERY actual stage shape",records);
    require(receipt.count==count && receipt.aux==count && receipt.checked==values && receipt.mismatches==0,"EVERY actual count/prefix/coord fully checked before lossless dedup",records);
    if(stage==0) input_checked+=values;
    else if(stage==1) flat_checked+=values;
    else coordinates_checked+=values;
    ++records;
  }
  Row extra;
  require(!row(ledger,extra),"no extra actual ledger rows");
  require(std::fclose(ledger)==0,"ledger close");
  FILE* coverage=std::fopen((directory+"/coverage.txt").c_str(),"r");
  unsigned long long recorded_rows,recorded_inputs,recorded_flats,recorded_coords;
  if(!coverage || std::fscanf(coverage,"records=%llu\ninput_values_bitchecked=%llu\nselected_flat_values_checked=%llu\ncoordinate_values_checked=%llu",
     &recorded_rows,&recorded_inputs,&recorded_flats,&recorded_coords)!=4) { std::fprintf(stderr,"Missing actual coverage footer\n"); std::exit(2); }
  require(recorded_rows==records && recorded_inputs==input_checked && recorded_flats==flat_checked && recorded_coords==coordinates_checked,"actual coverage footer exact");
  require(std::fclose(coverage)==0,"coverage close");
  printf("actual rows=%d cols=%d repeats=%d groups=2 types=5 calls=%d stage_records=%llu input_values_bitchecked=%llu selected_flat_values_checked=%llu coordinate_values_checked=%llu canonical_raw_bytes=%llu canonical_selected_total=%llu independent_MT_words=%llu independent_rejections=%llu canonical_source_math_checks=%llu\n",
    rows,cols,repeats,repeats*10,(unsigned long long)records,(unsigned long long)input_checked,
    (unsigned long long)flat_checked,(unsigned long long)coordinates_checked,(unsigned long long)canonical_bytes,
    (unsigned long long)sum_counts,(unsigned long long)independent.words,(unsigned long long)independent.rejected,
    (unsigned long long)(checks-canonical_checks_before));
}
int main(int argc,char** argv)
{
  if(argc!=2 && argc!=3) { std::fprintf(stderr,"Usage: %s --fixtures | --full directory | --capture directory\n",argv[0]); return 2; }
  fixtures();
  if(argc==3 && (!std::strcmp(argv[1],"--full") || !std::strcmp(argv[1],"--capture")))
    actual(argv[2],!std::strcmp(argv[1],"--full"));
  else if(argc!=2 || std::strcmp(argv[1],"--fixtures")) return 2;
  printf("%s checks=%llu failures=%llu\n",failures?"FAIL":"PASS",(unsigned long long)checks,(unsigned long long)failures);
  return failures?1:0;
}
