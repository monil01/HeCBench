// Independent finite-state inversion and bit-at-a-time tANS oracle. Production
// remains the four-phase MULTIANS decoder; this oracle is test-only.
#include "multians.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <numeric>
#include <random>
#include <string>

static unsigned long long checks=0, bytes_checked=0, cases=0;
static void require(bool b,const char *what) {
  ++checks; if(!b) throw std::runtime_error(what);
}
static std::vector<std::uint32_t> pack(std::shared_ptr<CUHDCodetable> d) {
  std::vector<std::uint32_t> words(d->get_size());
  for(size_t i=0;i<words.size();++i) {
    const auto a=d->get()[i];
    words[i]=a.next_state|(std::uint32_t(a.symbol)<<16)|(std::uint32_t(a.min_num_bits)<<24);
  }
  return words;
}
struct Model { std::vector<unsigned> symbol,base; };
static Model inverse_model(const Distribution& distribution, std::shared_ptr<ANSEncoderTable> e) {
  const size_t n=e->number_of_symbols,N=e->number_of_states;
  Model m; m.symbol.resize(N); m.base.resize(N);
  std::vector<double> priority(n);
  std::vector<unsigned> next(n);
  size_t sum=0;
  for(size_t s=0;s<n;++s) {
    const size_t f=distribution.dist->at(s); sum+=f;
    require(f>0,"nonpositive symbol frequency");
    require(distribution.prob->at(s)==double(f)/N,"frequency probability normalization");
    next[s]=f; priority[s]=0.5/distribution.prob->at(s);
  }
  require(sum==N,"frequency total != state count");
  for(size_t i=0;i<N;++i) {
    size_t best=0;
    for(size_t s=1;s<n;++s) if(priority[s]<priority[best]) best=s;
    m.symbol[i]=best; m.base[i]=next[best]++;
    priority[best]+=1/distribution.prob->at(best);
  }
  // Invert each decoder state by repeated binary multiplication, independently
  // of the encoder table construction and state-scheduling data structures.
  std::vector<unsigned char> seen(n*N,0);
  for(size_t i=0;i<N;++i) for(unsigned bits=0;bits<16;++bits) {
    const std::uint64_t lo=std::uint64_t(m.base[i])<<bits;
    if(lo>=2*N) break;
    for(std::uint64_t x=std::max<std::uint64_t>(N,lo);x<std::min<std::uint64_t>(2*N,lo+(1u<<bits));++x) {
      const unsigned s=m.symbol[i],j=x-N;
      require(!seen[s*N+j]++,"non-bijective tANS transition");
      const auto a=e->table[s][j];
      require(a.next_state==N+i && a.code_sequence==x-lo && a.code_length==bits && a.symbol==s,
              "encoder transition differs from independent tANS inverse");
    }
  }
  for(unsigned char v:seen) require(v==1,"uncovered symbol/state encoder index");
  return m;
}
static void verify_bits(SYMBOL_TYPE *data,size_t n,std::shared_ptr<ANSEncoderTable> e,
                        std::shared_ptr<CUHDInputBuffer> in,const Model& model) {
  const size_t N=e->number_of_states;
  std::vector<std::uint32_t> words;
  std::uint32_t word=0,state=0,last_rem=0,last_len=0;
  unsigned occupied=0;
  for(size_t j=0;j<n;++j) {
    const auto a=e->table[data[j]][state];
    for(unsigned bit=a.code_length;bit>0;--bit) {
      word=word*2+((a.code_sequence>>(bit-1))&1u);
      if(++occupied==32) { words.push_back(word); word=0; occupied=0; }
    }
    state=a.next_state-N; last_rem=a.code_sequence; last_len=a.code_length;
  }
  // Preserve SOURCE's irrelevant final low padding too, not just payload bits.
  std::uint32_t padding=occupied+last_len>=32?last_rem>>(occupied+last_len-32):0;
  words.push_back((occupied?word<<(32-occupied):0)|padding);
  std::reverse(words.begin(),words.end());
  require(words.size()==in->get_compressed_size(),"bitwise encoder word count");
  require(in->get_first_state()==state+N,"final state metadata");
  require(in->get_first_bit()==occupied,"first-bit metadata");
  for(size_t j=0;j<words.size();++j) require(words[j]==in->get_compressed_data()[j],"independent encoder bit packing");
  // Independent scalar mathematical ANS state inversion with GLOBAL bit cursor;
  // no production window primitive, subsequences, sync, scan, packed table.
  size_t cursor=32-in->get_first_bit();
  state=in->get_first_state();
  for(size_t j=n;j>0;--j) {
    require(state>=N && state<2*N,"independent decoder state range");
    const unsigned row=state-N;
    require(model.symbol[row]==data[j-1],"independent reverse-symbol codec roundtrip");
    state=model.base[row];
    unsigned bits=0;
    while((std::uint64_t(state)<<bits)<N) ++bits;
    std::uint32_t rem=0;
    for(unsigned b=0;b<bits;++b) {
      require(cursor/32<words.size(),"independent bit cursor beyond encoded payload");
      rem|=((words[cursor/32]>>(cursor%32))&1u)<<b; ++cursor;
    }
    state=(state<<bits)|rem;
  }
  require(state==N,"codec did not restore initial state");
  bytes_checked+=n;
}
static void artifact(const char *dir,unsigned index,const Distribution& dist,
    std::shared_ptr<CUHDInputBuffer> input,const std::vector<std::uint32_t>& table,
    const std::vector<unsigned char>& out) {
  if(!dir) return;
  char path[4096];
  if(snprintf(path,sizeof(path),"%s/model%02u.bin",dir,index)>=int(sizeof(path))) throw std::runtime_error("artifact path too long");
  FILE *f=fopen(path,"wb"); if(!f) throw std::runtime_error("artifact open failed");
  std::uint64_t meta[4]={out.size(),input->get_compressed_size(),input->get_first_state(),input->get_first_bit()};
  bool ok=fwrite(meta,sizeof(meta),1,f)==1;
  for(size_t n:*dist.dist) { std::uint64_t v=n; ok=(fwrite(&v,sizeof(v),1,f)==1)&&ok; }
  ok=(fwrite(table.data(),sizeof(std::uint32_t),table.size(),f)==table.size())&&ok;
  ok=(fwrite(input->get_compressed_data(),sizeof(UNIT_TYPE),meta[1],f)==meta[1])&&ok;
  ok=(fwrite(out.data(),1,out.size(),f)==out.size())&&ok;
  const int closed=fclose(f);
  require(ok && !closed,"artifact write failed");
}
static void roundtrip(const Distribution& dist,std::shared_ptr<ANSEncoderTable> e,
    const Model& model,size_t n,unsigned seed,const char *dir=nullptr,unsigned model_index=0) {
  auto random=ANSTableGenerator::generate_test_data(dist.dist,n,e->number_of_states,seed);
  auto input=ANSEncoder::encode(random->data(),n,e);
  verify_bits(random->data(),n,e,input,model);
  auto d=ANSTableGenerator::get_decoder_table(e);
  auto table=pack(d);
  for(size_t i=0;i<table.size();++i) {
    require(d->get()[i].symbol==model.symbol[i] && d->get()[i].next_state==model.base[i],"independent decoder table");
  }
  const size_t subseqs=SDIV(input->get_compressed_size(),4),blocks=SDIV(subseqs,128);
  std::vector<uint4> sync(subseqs);
  std::vector<std::uint32_t> offsets(subseqs);
  std::vector<std::uint8_t> seams(blocks),out(n,0xA5);
  cuhd::CUHDGPUDecoder::decode(input->get_compressed_data(),input->get_compressed_size(),
    out.data(),n,table.data(),sync.data(),offsets.data(),seams.data(),
    input->get_first_state(),input->get_first_bit(),e->number_of_states,11,4,128);
  for(size_t j=0;j<n;++j) {
    if(out[j]!=(*random)[n-1-j]) fprintf(stderr,"roundtrip n=%zu byte=%zu got=%u expected=%u words=%zu bit=%zu state=%zu\n",
      n,j,unsigned(out[j]),unsigned((*random)[n-1-j]),input->get_compressed_size(),input->get_first_bit(),input->get_first_state());
    require(out[j]==(*random)[n-1-j],"four-phase decoder roundtrip/all output bytes");
  }
  // Every subsequence has its own exact prefix interval and valid sync point,
  // including last partial groups and both 128/512-subsequence seams.
  require(offsets[0]==0,"nonzero exclusive prefix origin");
  std::vector<uint4> expected(subseqs);
  std::vector<unsigned> counts(subseqs);
  size_t cursor=32-input->get_first_bit();
  unsigned state=input->get_first_state();
  while(cursor<subseqs*128) {
    const size_t bucket=cursor/128;
    expected[bucket]={unsigned((cursor/32)%4),unsigned(cursor%32),0,state};
    ++counts[bucket];
    state=model.base[state-e->number_of_states];
    unsigned bits=0;
    while((std::uint64_t(state)<<bits)<e->number_of_states) ++bits;
    unsigned rem=0;
    for(unsigned b=0;b<bits;++b,++cursor) {
      const size_t unit=cursor/32;
      const unsigned word=unit<input->get_compressed_size()?input->get_compressed_data()[unit]:0;
      rem|=((word>>(cursor%32))&1u)<<b;
    }
    state=(state<<bits)|rem;
  }
  unsigned prefix=0;
  for(size_t j=0;j<subseqs;++j) {
    require(sync[j].w>=e->number_of_states && sync[j].w<2*e->number_of_states,"uninitialized logical subsequence state");
    require(sync[j].x<4 && sync[j].y<32,"invalid sync bit/unit");
    require(sync[j].z==offsets[j],"prefix scatter failed");
    require(j==0 || offsets[j]>=offsets[j-1],"exclusive prefix not monotonic");
    require(sync[j].x==expected[j].x && sync[j].y==expected[j].y && sync[j].w==expected[j].w,
            "subsequence synchronization differs from independent global bit walk");
    require(offsets[j]==prefix,"subsequence output prefix differs from independent symbol counts");
    prefix+=counts[j];
  }
  std::reverse(out.begin(),out.end());
  artifact(dir,model_index,dist,input,table,out);
  ++cases;
}
static void failures() {
  unsigned char byte=0;
  bool caught=false;
  try { ANSEncoder::encode(&byte,0,nullptr); }
  catch(const std::invalid_argument&) { caught=true; }
  require(caught,"empty codec input was not rejected");
  for(unsigned which=0;which<12;++which) {
    std::uint32_t input[8]={},table[1024]={},sizes[1]={};
    uint4 sync[1]={}; unsigned char output[1]={},seams[1]={};
    caught=false;
    try {
      cuhd::CUHDGPUDecoder::decode(which==0?nullptr:input,which==1?0:1,
        which==2?nullptr:output,which==3?0:1,table,sync,sizes,seams,
        which==4?0:1024,which==5?33:0,which==6?0:1024,
        which==7?32:11,which==8?0:(which==9?3:4),which==10?0:(which==11?1025:128));
    } catch(const std::invalid_argument&) { caught=true; }
    require(caught,"invalid decoder configuration not rejected");
  }
  printf("PASS 13 expected invalid codec API rejections\n");
}
int main(int argc,char **argv) {
  try {
    const bool full=argc==3 && std::string(argv[1])=="--full";
    if(argc!=1 && !full) throw std::runtime_error("Usage: accuracy [--full existing_artifact_dir]");
    failures();
    unsigned models=0;
    for(float lambda=0.1f;lambda<2.5f;lambda+=0.16) {
      auto dist=ANSTableGenerator::generate_distribution(5,256,1024,[&](double x){return lambda*exp(-lambda*x);});
      auto t=ANSTableGenerator::generate_table(dist.prob,dist.dist,nullptr,256,1024);
      auto e=ANSTableGenerator::generate_encoder_table(t);
      auto model=inverse_model(dist,e);
      if(full) roundtrip(dist,e,model,10*1024*1024,5,argv[2],models);
      else {
        const size_t sizes[]={1,2,3,7,31,32,33,127,128,129,511,512,513,2047,2048,2049,8191,8192,8193,32767};
        for(size_t n:sizes) roundtrip(dist,e,model,n,5);
      }
      printf("model=%u lambda=%a all 256x1024 transitions / codec cases PASS\n",models,double(lambda));
      ++models;
    }
    require(models==15,"missing original lambda model");
    printf("PASS %llu mathematical/source-index checks; %llu independent decoded bytes; %llu codec cases; 15 original models\n",checks,bytes_checked,cases);
    return 0;
  } catch(const std::exception &e) { fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
