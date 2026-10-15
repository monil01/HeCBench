// Tests may instantiate EXISTING source templates; no new template is authored.
#define main production_main_for_tests
#include "histogram_compare_base.cpp"
#undef main
#include <cstdint>
#include <limits>
#include <cmath>
#include <stdexcept>
void original_gold(int,const void*,int,int,unsigned int*);
void original_image(unsigned char*,int,int,int);
static uint64_t assertions=0,partial_values=0,output_values=0,input_values=0;
static void need(bool ok,const char* why){++assertions;if(!ok)throw std::runtime_error(why);}
static void seed() {unsigned int s[]={0x123,0x234,0x345,0x456};mersenne::init_by_array(s,4);g_num_rand_samples=0;}
// Independent circular-index MT recurrence (test only), rather than calling
// the production generator twice. Unsigned32 arithmetic is modulo2^32.
static uint32_t mt_math[624];static unsigned mt_pos;
static void math_seed() {
  mt_math[0]=19650218;
  for(unsigned i=1;i<624;++i)mt_math[i]=1812433253u*(mt_math[i-1]^(mt_math[i-1]>>30))+i;
  unsigned i=1,j=0;const uint32_t keys[]={0x123,0x234,0x345,0x456};
  for(unsigned k=0;k<624;++k){mt_math[i]=(mt_math[i]^((mt_math[i-1]^(mt_math[i-1]>>30))*1664525u))+keys[j]+j;if(++i==624){mt_math[0]=mt_math[623];i=1;}j=(j+1)%4;}
  for(unsigned k=0;k<623;++k){mt_math[i]=(mt_math[i]^((mt_math[i-1]^(mt_math[i-1]>>30))*1566083941u))-i;if(++i==624){mt_math[0]=mt_math[623];i=1;}}
  mt_math[0]=0x80000000;mt_pos=624;
}
static uint32_t math_draw() {
  if(mt_pos==624){for(unsigned i=0;i<624;++i){uint32_t v=(mt_math[i]&0x80000000u)|(mt_math[(i+1)%624]&0x7fffffffu);mt_math[i]=mt_math[(i+397)%624]^(v/2)^((v%2)*0x9908b0dfu);}mt_pos=0;}
  uint32_t v=mt_math[mt_pos++];v^=v>>11;v^=(v<<7)&0x9d2c5680u;v^=(v<<15)&0xefc60000u;return v^(v>>18);
}
static void rng_tests() {
  const uint32_t known[]={1067595299u,955945823u,477289528u,4107218783u,4228976476u,3344332714u,3355579695u,227628506u,810200273u,2591290167u};
  seed();math_seed();for(uint32_t v:known){need(mersenne::genrand_int32()==v,"published MT array-seed vector");need(math_draw()==v,"independent MT known vector");}
  for(int entropy=-1;entropy<=4;++entropy){seed();math_seed();for(int i=0;i<10000;++i){unsigned char actual;RandomBits(actual,entropy);uint32_t word=255;for(int j=0;j<=entropy;++j)word&=math_draw();need(actual==(entropy==-1?0:word),"RandomBits byte projection/entropy/RNG order");}need(g_num_rand_samples==(entropy+1)*10000,"actual source RNG draw count");}
}
static unsigned sample_bin(const unsigned char* bytes,int kind,size_t pixel,int channel,int bins) {
  if(kind==1)return bytes[pixel];
  if(kind==2)return bytes[4*pixel+channel];
  float value;memcpy(&value,bytes+16*pixel+4*channel,4);
  need(std::isfinite(value)&&value>=0&&value<1,"float histogram domain");
  // Long-double floor partitions [0,1) independently of source FP32 decoding.
  return unsigned(floorl(static_cast<long double>(value)*bins));
}
static void frequency(const unsigned char* bytes,int kind,int width,int height,int channels,int bins,std::vector<uint64_t>& full,std::vector<uint64_t>* partial) {
  full.assign(channels*bins,0);if(partial)partial->assign(size_t(256)*channels*bins,0);
  for(size_t i=0;i<size_t(width)*height;++i)for(int c=0;c<channels;++c){unsigned b=sample_bin(bytes,kind,i,c,bins);need(b<unsigned(bins),"bin outside source counter allocation");++full[c*bins+b];if(partial){size_t row=i/width,col=i%width;size_t g=(row%64)*4+(col%512)/128;++(*partial)[g*channels*bins+c*bins+b];}}
}
static void fixtures() {
  rng_tests();
  for(unsigned word=0;word<65536;++word){unsigned char p[2]={static_cast<unsigned char>(word),static_cast<unsigned char>(word>>8)};uchar4 v;ParseTgaPixel(v,p,2);need(v.x==((word/1024)%32)*8&&v.y==((word/32)%32)*8&&v.z==(word%32)*8&&v.w==(word/32768)*128,"exhaustive16-bit BGR/alpha packing");}
  for(int bytes=3;bytes<=4;++bytes)for(int i=0;i<256;++i){unsigned char p[4]={static_cast<unsigned char>(i),static_cast<unsigned char>(255-i),static_cast<unsigned char>(i^93),static_cast<unsigned char>(i^172)};uchar4 v;ParseTgaPixel(v,p,bytes);need(v.x==p[2]&&v.y==p[1]&&v.z==p[0]&&v.w==(bytes==4?p[3]:0),"24/32-bit channel packing");}
  for(int b=0;b<256;++b){float edge=float(b)/256;for(float x:{std::nextafter(edge,-INFINITY),edge,std::nextafter(edge,INFINITY)})if(x>=0&&x<1){float4 p={x,x,x,x};unsigned int bins[3];DecodePixel<256>(p,bins);need(bins[0]==unsigned(floorl(static_cast<long double>(x)*256)),"every FP32 bin boundary/adjacent representable value");}}
  const int dims[][2]={{0,0},{1,1},{31,3},{127,4},{128,63},{129,64},{511,65},{512,64},{513,67},{1025,129}};
  for(const auto& dim:dims){int w=dim[0],h=dim[1],n=w*h;std::vector<uchar4> rgba(n);std::vector<unsigned char> gray(n);std::vector<float4> fp(n);std::vector<unsigned> visits(n,0);
    for(int i=0;i<n;++i){unsigned v=unsigned(i);rgba[i]={static_cast<unsigned char>(v),static_cast<unsigned char>(v/256),static_cast<unsigned char>(v*37),static_cast<unsigned char>(v*113)};gray[i]=static_cast<unsigned char>((unsigned(rgba[i].x)+rgba[i].y+rgba[i].z)/3);fp[i]={rgba[i].x/256.f,rgba[i].y/256.f,rgba[i].z/256.f,rgba[i].w/256.f};}
    // Explicit logical-lane schedule checked against unique row-major ownership.
    for(int g=0;g<256;++g)for(int t=0;t<128;++t){int gid=128*g+t;for(int col=gid%512;col<w;col+=512)for(int row=gid/512;row<h;row+=64)++visits[row*w+col];}
    for(unsigned v:visits)need(v==1,"logical team/lane pixel partition omitted/duplicated");
    for(int kind=1;kind<=3;++kind){int c=kind==1?1:3;const void* p=kind==1?static_cast<void*>(gray.data()):(kind==2?static_cast<void*>(rgba.data()):static_cast<void*>(fp.data()));std::vector<uint64_t> math;frequency(static_cast<const unsigned char*>(p),kind,w,h,c,256,math,nullptr);std::vector<unsigned int> gold(c*256),out(c*256+2,0xdeadbeef);original_gold(kind,p,w,h,gold.data());
      for(int family=1;family<=2;++family)for(int repeat=0;repeat<2;++repeat){std::fill(out.begin()+1,out.end()-1,0xbabeface);if(kind==1){if(family==1)run_smem_atomics<1,256>((uchar1*)p,w,h,out.data()+1,false);else run_gmem_atomics<1,256>((uchar1*)p,w,h,out.data()+1,false);}else if(kind==2){if(family==1)run_smem_atomics<3,256>((uchar4*)p,w,h,out.data()+1,false);else run_gmem_atomics<3,256>((uchar4*)p,w,h,out.data()+1,false);}else{if(family==1)run_smem_atomics<3,256>((float4*)p,w,h,out.data()+1,false);else run_gmem_atomics<3,256>((float4*)p,w,h,out.data()+1,false);}need(out.front()==0xdeadbeef&&out.back()==0xdeadbeef,"histogram output guards");for(int i=0;i<c*256;++i)need(out[i+1]==gold[i]&&out[i+1]==math[i],"all fixture bins source+independent frequency/reset");for(int channel=0;channel<c;++channel){uint64_t sum=0;for(int b=0;b<256;++b)sum+=out[1+channel*256+b];need(sum==unsigned(n),"fixture channel conservation");}}
    }
  }
  // Existing float template's64-bin specialization, not an added driver family.
  float4 pixels[256];for(int i=0;i<256;++i)pixels[i]={i/256.f,i/256.f,i/256.f,0};unsigned int out[192];run_smem_atomics<3,64>(pixels,256,1,out,false);for(unsigned v:out)need(v==4,"64-bin float interval cardinality");run_gmem_atomics<3,64>(pixels,256,1,out,false);for(unsigned v:out)need(v==4,"64-bin global float interval cardinality");
  unsigned int wrap=UINT_MAX;++wrap;need(wrap==0,"source uint32 modulo wrap semantics");
  unsigned a[]={1,2,3},b[]={1,9,3};need(CompareDeviceResults(a,b,3,false,false)!=0,"source comparator rejects mutation");
  puts("Bounded source/math/RNG/packing/partition/reset/edge gates PASS");
}
static void write_tga(const std::string& path,int width,int height,int type,int depth,const std::vector<unsigned char>& data,int id=0) {
  unsigned char h[18]={};h[0]=static_cast<unsigned char>(id);h[2]=static_cast<unsigned char>(type);h[12]=static_cast<unsigned char>(width);h[13]=static_cast<unsigned char>(width>>8);h[14]=static_cast<unsigned char>(height);h[15]=static_cast<unsigned char>(height>>8);h[16]=static_cast<unsigned char>(depth);
  FILE* f=fopen(path.c_str(),"wbx");if(!f)throw std::runtime_error("fixture path must be new");need(fwrite(h,1,18,f)==18,"fixture header write");for(int i=0;i<id;++i)fputc(0,f);need(fwrite(data.data(),1,data.size(),f)==data.size(),"fixture pixels write");need(fclose(f)==0,"fixture close");
}
static void tga_fixtures(const char* path) {
  std::string dir=path;std::vector<unsigned char> rgb={0,0,255,0,0,255,0,0,255,0,0,255,255,0,0,0,255,0};
  write_tga(dir+"/rgb24.tga",3,2,2,24,rgb);
  write_tga(dir+"/id200.tga",3,2,2,24,rgb,200);
  write_tga(dir+"/rle24.tga",3,2,10,24,{0x83,0,0,255,1,255,0,0,0,255,0});
  std::vector<unsigned char> raw={5};raw.insert(raw.end(),rgb.begin(),rgb.end());write_tga(dir+"/raw-rle24.tga",3,2,10,24,raw);
  std::vector<unsigned char> packed;for(unsigned w=0;w<65536;++w){packed.push_back(static_cast<unsigned char>(w));packed.push_back(static_cast<unsigned char>(w>>8));}write_tga(dir+"/packed16.tga",256,256,2,16,packed);
  write_tga(dir+"/rgba32.tga",2,1,2,32,{7,11,13,17,251,253,255,255});
  write_tga(dir+"/bad-run.tga",1,1,10,24,{0x81,0,0,255});
  write_tga(dir+"/bad-dim.tga",0,1,2,24,{});
  write_tga(dir+"/bad-type.tga",1,1,1,24,{0,0,0});
  write_tga(dir+"/bad-depth.tga",1,1,2,8,{0});
  write_tga(dir+"/bad-short.tga",2,1,2,24,{0,0,0});
  FILE* shortfile=fopen((dir+"/bad-header.tga").c_str(),"wbx");if(!shortfile)throw std::runtime_error("short fixture create");fputc(0,shortfile);fclose(shortfile);
  uchar4* pixels=nullptr;int width=0,height=0;
  for(const char* name:{"rgb24.tga","id200.tga","rle24.tga","raw-rle24.tga","packed16.tga","rgba32.tga","rgb24.tga"}){
    ReadTga(pixels,width,height,(dir+"/"+name).c_str());
    if(width==3){need(height==2,"TGA dimensions/order");for(int i=0;i<6;++i)need(pixels[i].x==rgb[3*i+2]&&pixels[i].y==rgb[3*i+1]&&pixels[i].z==rgb[3*i]&&pixels[i].w==0,"actual TGA raw/RLE/ID conversion");}
    else if(width==256){for(unsigned w=0;w<65536;++w)need(pixels[w].x==((w/1024)%32)*8&&pixels[w].y==((w/32)%32)*8&&pixels[w].z==(w%32)*8&&pixels[w].w==(w/32768)*128,"actual exhaustive TGA read/resize");}
    else {need(width==2&&height==1,"RGBA dimensions");need(pixels[0].x==13&&pixels[0].y==11&&pixels[0].z==7&&pixels[0].w==17&&pixels[1].x==255&&pixels[1].y==253&&pixels[1].z==251&&pixels[1].w==255,"actual RGBA including alpha");}
  }free(pixels);puts("TGA valid raw/RLE16/24/32/ID/resize fixtures PASS; negative files emitted for CLI tests");
}
static void read_exact(FILE* f,void* p,size_t size,size_t n){if(fread(p,size,n,f)!=n)throw std::runtime_error("short histogram capture");}
static void capture(const char* path) {
  FILE* f=fopen(path,"rb");if(!f)throw std::runtime_error("capture open failed");char magic[8];read_exact(f,magic,1,8);need(memcmp(magic,"HISTv001",8)==0,"capture version");
  const int width=1080,height=1920,n=width*height;std::vector<unsigned char> source_rgba(size_t(n)*4);original_image(source_rgba.data(),1920,1080,0);math_seed();for(unsigned char value:source_rgba)need(value==static_cast<unsigned char>(math_draw()),"full original CPU input vs independent MT byte stream");
  uint64_t calls=0;
  for(int kind=1;kind<=3;++kind){int channels=kind==1?1:3;int size=kind==1?1:(kind==2?4:16);uint32_t h[10];read_exact(f,h,4,10);need(h[0]==1&&h[1]==unsigned(kind)&&h[2]==0&&h[3]==width&&h[4]==height&&h[5]==unsigned(channels)&&h[6]==256&&h[7]==100&&h[8]==0&&h[9]==0,"original full input shape/family/iterations");
    void* raw=aligned_alloc(16,(size_t(n)*size+15)/16*16);if(!raw)throw std::bad_alloc();read_exact(f,raw,1,size_t(n)*size);auto* bytes=static_cast<unsigned char*>(raw);std::vector<unsigned int> native_gold(channels*256),source(channels*256);read_exact(f,native_gold.data(),4,native_gold.size());original_gold(kind,raw,width,height,source.data());
    for(int i=0;i<n;++i){const unsigned char* rgba=source_rgba.data()+4*i;if(kind==1){++input_values;need(bytes[i]==(unsigned(rgba[0])+rgba[1]+rgba[2])/3,"all actual gray averages vs original image");}else if(kind==2){for(int c=0;c<4;++c){++input_values;need(bytes[4*i+c]==rgba[c],"all actual RGBA bytes source CPU");}}else for(int c=0;c<4;++c){float v;memcpy(&v,bytes+16*i+4*c,4);++input_values;need(v==float(rgba[c])/256,"all actual FP32 conversion values including unused alpha");}}
    std::vector<uint64_t> freq,partial;frequency(bytes,kind,width,height,channels,256,freq,&partial);for(size_t i=0;i<freq.size();++i)need(native_gold[i]==source[i]&&native_gold[i]==freq[i],"all actual nativeGold/sourceCPU/independent bins");
    std::vector<unsigned int> actual_partial(partial.size()),out(freq.size());
    for(int family=1;family<=2;++family)for(int iteration=0;iteration<=100;++iteration){read_exact(f,h,4,10);need(h[0]==2&&h[1]==unsigned(kind)&&h[2]==unsigned(family)&&h[3]==width&&h[4]==height&&h[5]==unsigned(channels)&&h[6]==256&&h[7]==unsigned(iteration==0)&&h[8]==0&&h[9]==0,"every original warmup/timed call, family/order/shapes");SerialWork work;read_exact(f,&work,sizeof(work),1);need(work.lanes==32768&&work.pixels==unsigned(n)&&work.clears==256u*(channels*256+(family==1?3:0))&&work.publishes==(family==1?256u*channels*256:0)&&work.reductions==256u*channels*256,"all actual logical stages and work counters");read_exact(f,actual_partial.data(),4,actual_partial.size());read_exact(f,out.data(),4,out.size());for(size_t i=0;i<partial.size();++i){++partial_values;need(actual_partial[i]==partial[i],"every actual team/channel/bin partial vs independent ownership-frequency");}for(size_t i=0;i<freq.size();++i){++output_values;need(out[i]==freq[i]&&out[i]==source[i]&&out[i]==native_gold[i],"every actual call/bin vs sourceCPU and independent frequency");}for(int c=0;c<channels;++c){uint64_t sum=0;for(int b=0;b<256;++b)sum+=out[c*256+b];need(sum==unsigned(n),"every actual channel count conservation");}++calls;}
    free(raw);printf("Full actual kind%d all202 calls/partials/outputs/input source+independent PASS\n",kind);fflush(stdout);
  }
  need(calls==606,"all606 original calls captured");need(fgetc(f)==EOF,"extra/missing capture records");fclose(f);printf("Full original native artifact PASS calls=%llu partial_values=%llu output_values=%llu input_values=%llu\n",(unsigned long long)calls,(unsigned long long)partial_values,(unsigned long long)output_values,(unsigned long long)input_values);
}
int main(int argc,char**argv){try{if(argc==1)fixtures();else if(argc==3&&strcmp(argv[1],"--make-fixtures")==0)tga_fixtures(argv[2]);else if(argc==2)capture(argv[1]);else throw std::runtime_error("usage: check [full-standard-capture] or check --make-fixtures new-owned-dir");printf("Histogram source/independent gates PASS assertions=%llu\n",(unsigned long long)assertions);return 0;}catch(const std::exception& e){fprintf(stderr,"Histogram check FAIL: %s (assertions=%llu)\n",e.what(),(unsigned long long)assertions);return 1;}}
