#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <climits>
#include "kernels.h"
#include "source_cpu.h"
#include "math_oracle.h"
static void need(bool ok,const char* why) {if(!ok){fprintf(stderr,"FAIL: %s\n",why);exit(1);}}
static uint32_t rotl32(uint32_t x,int n){return Chacha20Block::rotl32(x,n);}
static std::vector<uint8_t> decode(const char* text) {
  std::vector<uint8_t> out;
  for(size_t i=0;text[i];i+=2) {unsigned int byte=0;need(sscanf(text+i,"%2x",&byte)==1,"hex fixture");out.push_back(byte);}
  return out;
}
static std::string encode(const uint8_t* bytes,size_t size) {
  const char* hex="0123456789abcdef";std::string text;
  for(size_t i=0;i<size;++i){text+=hex[bytes[i]>>4];text+=hex[bytes[i]&15];}return text;
}
static void table_init(uint8_t* table) {
  memset(table,0,256);
  for(int i=0;i<10;++i) table[i+'0']=i;
  for(int i=0;i<26;++i) table[i+'a']=table[i+'A']=i+10;
}
static void fixture(const uint8_t key[32],const uint8_t nonce[8],uint64_t counter,size_t size) {
  std::vector<uint8_t> plain(size),production(size),source(size),independent(size);
  for(size_t i=0;i<size;++i) plain[i]=production[i]=source[i]=independent[i]=(i*197+size)%256;
  Chacha20 cipher(key,nonce,counter);SourceCipher ref(key,nonce,counter);
  cipher.crypt(production.data(),size);ref.crypt(source.data(),size);
  math_oracle::crypt(key,nonce,counter,independent.data(),size);
  need(production==source && production==independent,"every cipher byte sourceCPU and independent matrix math");
  need(memcmp(cipher.block.state,ref.block.state,64)==0 && cipher.position==ref.position,"all source final state words/position");
  const uint64_t advanced=counter+(size+63)/64;
  need(cipher.block.state[12]==uint32_t(advanced) && cipher.block.state[13]==uint32_t(advanced>>32),"64-bit counter carry/wrap modulo");
  need(cipher.block.state[14]==math_oracle::word(nonce) && cipher.block.state[15]==math_oracle::word(nonce+4),"counter wrap never changes nonce");
  if(size) {
    uint8_t last[64];math_oracle::block(key,nonce,advanced-1,last);
    need(memcmp(last,cipher.keystream8,64)==0 && memcmp(last,ref.keystream8,64)==0,"all last-block keystream bytes exact");
  }
  Chacha20 decrypt(key,nonce,counter);decrypt.crypt(production.data(),size);need(production==plain,"roundtrip known plaintext");
  Chacha20 split(key,nonce,counter);production=plain;
  uint8_t empty=0;
  uint8_t* split_bytes=size ? production.data():&empty;
  size_t start=0;
  for(size_t part:{0,1,7,63,2,64,129,11,1024}) {
    size_t take=part<size-start?part:size-start;
    split.crypt(split_bytes+start,take);start+=take;
  }
  split.crypt(split_bytes+start,size-start);
  need(production==independent && split.position==cipher.position && memcmp(split.block.state,cipher.block.state,64)==0,"fragmented tails/zero calls preserve stream state");
  uint64_t original[4][4],mixed[4][4];math_oracle::initial(key,nonce,counter,original);
  for(int r=0;r<4;++r) for(int c=0;c<4;++c) mixed[r][c]=original[r][c];
  math_oracle::permute(mixed);math_oracle::permute(mixed,true);
  need(memcmp(original,mixed,sizeof(mixed))==0,"inverse20-round permutation recovers every initial state field");
}
static void fixtures() {
  static_assert(sizeof(uint32_t)==4 && CHAR_BIT==8,"source32-bit words/8-bit bytes");
  for(int byte=0;byte<256;++byte) {
    uint8_t packed[4]={uint8_t(byte),uint8_t(byte^0xff),uint8_t(byte+93),uint8_t(byte+197)},unpacked[4];
    uint32_t word=Chacha20Block::pack4(packed);
    Chacha20Block::unpack4(word,unpacked);
    need(word==math_oracle::word(packed) && memcmp(packed,unpacked,4)==0,"all byte values/unsigned LE pack-unpack");
    for(int n=1;n<32;++n) need(Chacha20Block::rotl32(word,n)==math_oracle::rotate(word,n),"all rotation widths exact modulo32");
  }
  uint32_t qr[4]={0x11111111,0x01020304,0x9b8d6f43,0x01234567};
  CHACHA20_QUARTERROUND(qr,0,1,2,3)
  const uint32_t expected[]={0xea2a92f4,0xcb1cf8ce,0x4581472e,0x5881c4bb};
  need(memcmp(qr,expected,sizeof(qr))==0,"RFC8439 quarterround known vector");
  uint64_t a=0x11111111,b=0x01020304,c=0x9b8d6f43,d=0x01234567;
  math_oracle::quarter(a,b,c,d);need(a==qr[0] && b==qr[1] && c==qr[2] && d==qr[3],"independent quarterround known vector");
  math_oracle::inverse(a,b,c,d);need(a==0x11111111 && b==0x01020304 && c==0x9b8d6f43 && d==0x01234567,"quarterround inverse");
  uint8_t key[32]={},nonce[8]={},bytes[64];
  auto known=decode("76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7da41597c5157488d7724e03fb8d84a376a43b8f41518a11cc387b669b2ee6586");
  Chacha20Block zero(key,nonce);zero.next(bytes);need(memcmp(bytes,known.data(),64)==0,"RFC8439 A1 zero-state block equivalent layout");
  math_oracle::block(key,nonce,0,bytes);need(memcmp(bytes,known.data(),64)==0,"independent zero block known vector");
  for(int i=0;i<32;++i) key[i]=i;
  nonce[3]=0x4a;
  known=decode("10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4ed2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e");
  Chacha20Block mapped(key,nonce);mapped.set_counter(0x0900000000000001ULL);mapped.next(bytes);
  need(memcmp(bytes,known.data(),64)==0,"RFC8439 2.3.2 explicitly mapped identical16-word state, not IETF nonce change");
  math_oracle::block(key,nonce,0x0900000000000001ULL,bytes);need(memcmp(bytes,known.data(),64)==0,"independent mapped known vector");
  Chacha20Block words_api(key,nonce);words_api.set_counter(0x0900000000000001ULL);
  uint32_t words[16];words_api.next(words);
  for(int i=0;i<16;++i) need(words[i]==math_oracle::word(known.data()+4*i),"uint32 output overload known vector");
  size_t cases=0;
  for(int kind=0;kind<4;++kind) {
    for(int i=0;i<32;++i) key[i]=kind==0?0:kind==1?i:kind==2?255:(i*173+151)%256;
    for(int i=0;i<8;++i) nonce[i]=kind==0?0:kind==1?i:kind==2?255:(i*131+217)%256;
    for(uint64_t counter:{0ULL,1ULL,0xfffffffeULL,0xffffffffULL,0x100000000ULL,0x123456789abcdef0ULL,0xffffffffffffffffULL})
      for(size_t size:{0,1,2,63,64,65,127,128,129,255,256,257,375,511,512,513,1025}) {fixture(key,nonce,counter,size);++cases;}
  }
  // Source stride coverage crosses256,512,768 logical byte boundaries.
  uint8_t table[256];table_init(table);
  for(size_t size:{1,8,32,255,256,257,513,1025}) {
    std::vector<uint8_t> values(size),actual(size,0),expected_raw(size,0);
    for(size_t i=0;i<size;++i) values[i]=(i*167+241)%256;
    std::string text=encode(values.data(),size);
    for(int lane=0;lane<256;++lane) hex_to_raw(text.c_str(),text.size(),actual.data(),table,lane,256);
    need(actual==values,"every strided decode byte incl high bit/second stride");
    std::string k=encode(key,32),n=encode(nonce,8);
    uint8_t rk[32],rn[8],sk[32],sn[8];std::vector<uint8_t> prod(size,0),src(size,0);
    KernelState pstate={},sstate={};
    test_keystreams(k.c_str(),n.c_str(),text.c_str(),table,rk,rn,actual.data(),prod.data(),64,16,text.size(),&pstate);
    source_launch(k.c_str(),n.c_str(),text.c_str(),table,sk,sn,expected_raw.data(),src.data(),64,16,text.size(),sstate);
    need(actual==values && expected_raw==values && prod==src && memcmp(rk,sk,32)==0 && memcmp(rn,sn,8)==0 && memcmp(pstate.words,sstate.words,64)==0 && memcmp(pstate.keystream,sstate.keystream,64)==0 && pstate.position==sstate.position,"full logical launch source arrays/state exact");
    std::vector<uint8_t> independent(size);math_oracle::crypt(key,nonce,0,independent.data(),size);need(independent==prod,"full launch independent math");
  }
  printf("fixtures PASS: %zu cipher/state/keystream/carry/tail/roundtrip/inverse cases;8 full cooperative decoder launches; RFC8439 QR/zero/mapped-state known vectors; exact sourceCPU+independent matrix math\n",cases);
}
static std::vector<uint8_t> read(const std::string& path) {
  FILE* f=fopen(path.c_str(),"rb");need(f,"evidence open");std::vector<uint8_t> out;int value;
  while((value=fgetc(f))!=EOF) out.push_back(value);
  need(!ferror(f) && fclose(f)==0,"evidence read");return out;
}
static void full(const char* directory) {
  std::string dir=std::string(directory)+"/";
  auto key=read(dir+"key.bin"),nonce=read(dir+"nonce.bin"),expected=read(dir+"expected.bin"),cipher=read(dir+"cipher.bin"),state=read(dir+"state.bin"),last=read(dir+"last-block.bin");
  need(key.size()==32 && nonce.size()==8 && cipher.size()==256 && expected.size()==256 && state.size()==64 && last.size()==64,"actual full standard schema256-byte stream");
  for(int i=0;i<32;++i) need(key[i]==i,"actual fixed source key");
  for(int i=0;i<8;++i) need(nonce[i]==i,"actual fixed source nonce");
  SourceCipher source(key.data(),nonce.data());std::vector<uint8_t> src(cipher.size()),independent(cipher.size());
  source.crypt(src.data(),src.size());math_oracle::crypt(key.data(),nonce.data(),0,independent.data(),independent.size());
  need(src==cipher && cipher==expected && cipher==independent,"all actual ciphertext/keystream bytes sourceCPU+independent math+original vector");
  need(memcmp(state.data(),source.block.state,64)==0 && memcmp(last.data(),source.keystream8,64)==0,"actual all16 source state words and64 last-block bytes");
  uint64_t initial[4][4];math_oracle::initial(key.data(),nonce.data(),4,initial);
  for(int r=0;r<4;++r) for(int c=0;c<4;++c) need(math_oracle::word(state.data()+4*(r*4+c))==initial[r][c],"all actual independent final state words");
  uint8_t finalblock[64];math_oracle::block(key.data(),nonce.data(),3,finalblock);need(memcmp(finalblock,last.data(),64)==0 && source.position==64,"actual full last block independent math/position64");
  printf("FULL PASS: actual256 keystream/cipher/vector bytes,32 key,8 nonce,16 final state words,64 last-block bytes; four20round blocks/counter4/position64; sourceCPU+independent exact uint32 math\n");
}
int main(int argc,char** argv) {fixtures();if(argc==2) full(argv[1]);else need(argc==1,"accuracy [evidence]");}
