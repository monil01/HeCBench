// Modified 2026-10-15; GPLv3. Independent real-valued operator and integer RNG.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "kernels.h"

static uint64_t checks=0;
static void need(bool ok,const char *what) {++checks;if(!ok)throw std::runtime_error(what);}
struct Mapping {
  const float *values=nullptr;size_t bytes=0;
  Mapping(const char *directory,const char *name,size_t count) {
    char path[4096];int n=std::snprintf(path,sizeof(path),"%s/%s",directory,name);
    need(n>0&&size_t(n)<sizeof(path),"array path");int fd=open(path,O_RDONLY);need(fd>=0,"actual array open");
    struct stat st{};bytes=count*4;need(!fstat(fd,&st)&&uint64_t(st.st_size)==bytes,"whole actual array shape");
    void *p=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);close(fd);need(p!=MAP_FAILED,"actual array map");
    values=static_cast<const float*>(p);
  }
  ~Mapping() {if(values)munmap(const_cast<float*>(values),bytes);}
};
static void read_exact(FILE *f,void *p,size_t n) {need(std::fread(p,1,n,f)==n,"ledger truncation");}
static size_t image_count(params p) {return size_t(p.output_dim_b)*p.output_dim_c*(p.image_w+1)*(p.image_h+1);}
static size_t offset_count(params p) {return size_t(p.output_dim_b)*9*p.output_dim_w*p.output_dim_h;}
static size_t output_count(params p) {return size_t(p.output_dim_b)*p.output_dim_c*p.output_dim_w*p.output_dim_h;}

// No source LCG function: integer128 product, explicit low63 modular reduction.
static uint64_t next_state(uint64_t &state) {
  state=uint64_t(static_cast<unsigned __int128>(2806196910506780709ULL)*state+1)&0x7fffffffffffffffULL;
  return state;
}
// Round integer state to binary64 significand, ties-to-even, before conversion
// to FP32. This explicitly preserves the source's double THEN float rounding.
static uint64_t rounded_double_integer(uint64_t value) {
  if(!value)return 0;
  unsigned exponent=0;uint64_t t=value;
  if(t>>32) {t>>=32;exponent+=32;}if(t>>16) {t>>=16;exponent+=16;}
  if(t>>8) {t>>=8;exponent+=8;}if(t>>4) {t>>=4;exponent+=4;}
  if(t>>2) {t>>=2;exponent+=2;}if(t>>1)++exponent;
  if(exponent<=52)return value;
  unsigned shift=exponent-52;uint64_t q=value>>shift,rem=value&((uint64_t(1)<<shift)-1),half=uint64_t(1)<<(shift-1);
  if(rem>half||(rem==half&&(q&1)))++q;
  return q<<shift;
}
static float expected_offset(uint64_t state) {
  return static_cast<float>(static_cast<long double>(rounded_double_integer(state))*0x1p-63L);
}
static void rng_audit(const float *images,const float *weights,const float *horizontal,const float *vertical,
                      size_t ni,size_t no,uint64_t recorded_final) {
  uint64_t state=123,draws=0;
  for(size_t i=0;i<ni;++i) {
    uint64_t rounded=rounded_double_integer(next_state(state));++draws;
    need(rounded<0x8000000000000000ULL,"source byte-conversion finite representable domain");
    need(images[i]==float(rounded>>55),"every actual image including unused padding RNG draw");
  }
  for(size_t i=0;i<no;++i) {
    uint64_t rounded=rounded_double_integer(next_state(state));++draws;
    need(rounded<0x8000000000000000ULL,"source kernel-byte conversion domain");
    need(weights[i]==float(rounded>>55),"every actual kernel draw after ALL images");
  }
  for(size_t i=0;i<no;++i) {
    float h=expected_offset(next_state(state));float v=expected_offset(next_state(state));draws+=2;
    need(!std::memcmp(&h,horizontal+i,4),"every actual interleaved h double-to-float RNG");
    need(!std::memcmp(&v,vertical+i,4),"every actual interleaved v double-to-float RNG");
  }
  need(state==recorded_final,"actual final seed");
  std::printf("RNG PASS actual_draws=%llu image_fields=%llu kernel_fields=%llu paired_offset_fields=%llu final_seed=%llu\n",
    (unsigned long long)draws,(unsigned long long)ni,(unsigned long long)no,
    (unsigned long long)(2*no),(unsigned long long)state);std::fflush(stdout);
}
struct MathStats {
  uint64_t taps=0,partition_errors=0,bounds_errors=0,inverse_errors=0,floor_crossings=0;
  long double max_coordinate_error=0;
};
static long double ideal_cell(const float *images,const float *weights,const float *horizontal,const float *vertical,
                              params p,size_t flat,MathStats &stats) {
  size_t t=flat;int x=int(t%p.output_dim_w);t/=p.output_dim_w;
  int y=int(t%p.output_dim_h);t/=p.output_dim_h;
  int channel=int(t%p.output_dim_c),batch=int(t/p.output_dim_c);
  size_t plane=size_t(p.output_dim_w)*p.output_dim_h;
  size_t image_base=(size_t(batch)*p.output_dim_c+channel)*p.image_w*p.image_h;
  long double answer=0;
  for(int tap=0;tap<9;++tap) {
    int dx=tap%3,dy=tap/3;size_t k=(size_t(batch)*9+tap)*plane+size_t(y)*p.output_dim_w+x;
    long double xx=(static_cast<long double>(2*x+1)*(p.image_w-2))/(2*p.output_dim_w)+dx+horizontal[k]-.5L;
    long double yy=(static_cast<long double>(2*y+1)*(p.image_h-2))/(2*p.output_dim_h)+dy+vertical[k]-.5L;
    long double fx=std::floor(xx),fy=std::floor(yy),a=xx-fx,b=yy-fy;
    // Source floors FIRST, clamps the lower index, then forms/clamps lower+1.
    // It does NOT clamp the continuous coordinate before its fractional part.
    int left=int(fx),top=int(fy);
    if(left<0)left=0;
    if(left>=p.image_w)left=p.image_w-1;
    if(top<0)top=0;
    if(top>=p.image_h)top=p.image_h-1;
    int right=left+1,bottom=top+1;
    if(right>=p.image_w)right=p.image_w-1;
    if(bottom>=p.image_h)bottom=p.image_h-1;
    size_t addresses[]={image_base+size_t(top)*p.image_w+left,image_base+size_t(top)*p.image_w+right,
                        image_base+size_t(bottom)*p.image_w+left,image_base+size_t(bottom)*p.image_w+right};
    long double coeff[]={1-a-b+a*b,a-a*b,b-a*b,a*b};
    long double partition=coeff[0]+coeff[1]+coeff[2]+coeff[3];
    if(std::fabs(partition-1)>1e-15L)++stats.partition_errors;
    if(a<0||a>=1||b<0||b>=1)++stats.bounds_errors;
    long double sample=0;
    for(int corner=0;corner<4;++corner) {
      if(addresses[corner]>=size_t(p.output_dim_b)*p.output_dim_c*p.image_w*p.image_h)++stats.bounds_errors;
      sample+=coeff[corner]*images[addresses[corner]];
    }
    if(std::fabs(((xx-dx-horizontal[k]+.5L)*p.output_dim_w/(p.image_w-2)-.5L)-x)>1e-12L||
       std::fabs(((yy-dy-vertical[k]+.5L)*p.output_dim_h/(p.image_h-2)-.5L)-y)>1e-12L)++stats.inverse_errors;
    // Diagnostic source-coordinate roundoff, NOT a replacement in production.
    float sx=float(x+.5f)/p.output_dim_w*(p.image_w-2)+dx+horizontal[k]-.5f;
    float sy=float(y+.5f)/p.output_dim_h*(p.image_h-2)+dy+vertical[k]-.5f;
    stats.max_coordinate_error=std::max(stats.max_coordinate_error,std::max(std::fabs(xx-sx),std::fabs(yy-sy)));
    if(std::floor(sx)!=fx||std::floor(sy)!=fy)++stats.floor_crossings;
    answer+=sample*weights[k];++stats.taps;
  }
  return answer;
}
static void fixtures() {
  params p={2,2,3,4,9,7,6};size_t ni=image_count(p),no=offset_count(p),nout=output_count(p);
  float *images=new float[ni],*weights=new float[no],*h=new float[no],*v=new float[no];
  float actual[50],source[48];
  for(int mode=0;mode<4;++mode) {
    for(size_t i=0;i<ni;++i)images[i]=mode==0?7.f:float((17*i+31)%251);
    if(mode==1)for(int b=0;b<2;++b)for(int c=0;c<2;++c)for(int y=0;y<6;++y)for(int x=0;x<7;++x)
      images[((b*2+c)*6+y)*7+x]=float(2*x+3*y+11*c+23*b);
    for(size_t i=0;i<no;++i) {
      weights[i]=mode==0?1.f:float((i*7+3)%13);
      h[i]=mode==2?(-8.f+float(i%17)):float(i%4)*.25f;
      v[i]=mode==2?(9.f-float(i%19)):float((i+1)%4)*.25f;
    }
    actual[0]=actual[49]=-12345.f;
    car(images,weights,h,v,actual+1,p,1,1,nout);
    reference(images,weights,h,v,source,p,1,1);
    MathStats stats;
    for(size_t i=0;i<nout;++i) {
      need(!std::memcmp(actual+1+i,source+i,4),"fixtures literal original reference bit equality");
      long double expected=ideal_cell(images,weights,h,v,p,i,stats);
      need(std::fabs(expected-actual[i+1])<=1e-3L*std::max(1.L,std::fabs(expected)),"asymmetric affine edge independent bilinear");
      if(mode==0) {
        // Real constant9tap operator is63. FP32 interpolation/9term addition
        // is not bit-exact: conservative32 rounding steps bound its error.
        const long double u=0x1p-24L,bound=63.L*(32*u)/(1-32*u);
        need(std::fabs(expected-63.L)<1e-15L&&std::fabs(actual[i+1]-63.L)<=bound,
             "known constant9tap real63 with derived FP32 gamma32 bound");
      }
    }
    need(!stats.partition_errors&&!stats.bounds_errors&&!stats.inverse_errors,"fixture partition/support/inverse identities");
    need(actual[0]==-12345.f&&actual[49]==-12345.f,"full output guards");
  }
  // Explicit known rational support/rounding/edge cases, independent identities.
  need((1.L-.25L)*(1.L-.75L)*2+.25L*(1.L-.75L)*10+(1.L-.25L)*.75L*6+.25L*.75L*14==7.L,
       "asymmetric rational bilinear2,10,6,14 at quarter/threequarter =7");
  for(uint64_t value:{0ULL,1ULL,0x7fffffffffffffffULL,(1ULL<<62)+(1ULL<<38),
                      (1ULL<<62)+(1ULL<<38)+1,(1ULL<<62)+(1ULL<<38)-1}) {
    float native=float(double(value)/9223372036854775808.0),independent=expected_offset(value);
    need(!std::memcmp(&native,&independent,4),"integer double-round oracle controlled boundaries");
  }
  delete[]images;delete[]weights;delete[]h;delete[]v;
  std::printf("fixtures PASS checks=%llu constant_asymmetric_affine_edges=YES source_bits=exact rational_bilinear=YES double_round=YES\n",
              (unsigned long long)checks);
}
static void validate(const char *directory,const char *ledger_path,bool full_math) {
  FILE *f=std::fopen(ledger_path,"rb");need(f,"actual ledger open");uint64_t header[17];read_exact(f,header,sizeof(header));
  need(header[0]==0x4341524556494431ULL&&header[1]==1&&header[2]>0,"actual header");
  params p={int(header[3]),int(header[4]),int(header[5]),int(header[6]),int(header[7]),int(header[8]),int(header[9])};
  need(p.kernel_size==9&&header[10]==1&&header[11]==1,"literal9tap offsetunit/padding1");
  size_t ni=image_count(p),no=offset_count(p),nout=output_count(p);
  need(header[12]==ni&&header[13]==no&&header[14]==nout,"all original flattened counts");
  Mapping images(directory,"image.f32",ni),weights(directory,"kernel.f32",no),
    horizontal(directory,"offset_h.f32",no),vertical(directory,"offset_v.f32",no),
    actual(directory,"output.f32",nout),source(directory,"reference.f32",nout);
  uint64_t observed_fields=0;
  for(int id=1;id<=6;++id) {
    uint64_t iterations=id==5?header[2]:1,count=id==1?ni:(id<=4?no:nout);
    for(uint64_t iteration=0;iteration<iterations;++iteration) {
      uint64_t row[4];read_exact(f,row,sizeof(row));
      need(row[0]==uint64_t(id)&&row[1]==iteration&&row[2]==count&&row[3]==0,"every actual complete field comparison row");
      observed_fields+=count;
    }
  }
  float recorded_rmse;read_exact(f,&recorded_rmse,sizeof(recorded_rmse));uint64_t end[3];read_exact(f,end,sizeof(end));
  need(end[0]==header[2]&&end[1]==observed_fields&&end[2]==0x434152454e443031ULL,"actual footer counts");
  need(std::fgetc(f)==EOF,"actual ledger exactEOF");std::fclose(f);
  uint64_t source_bad=0,math_bad=0;long double max_error=0,max_relative=0,math_sse=0;float native_sse=0;
  size_t worst=0;MathStats stats;
  if(full_math)rng_audit(images.values,weights.values,horizontal.values,vertical.values,ni,no,header[15]);
  for(size_t i=0;i<nout;++i) {
    if(std::memcmp(actual.values+i,source.values+i,4))++source_bad;
    float diff=source.values[i]-actual.values[i];native_sse+=diff*diff;
    if(full_math) {
      long double real=ideal_cell(images.values,weights.values,horizontal.values,vertical.values,p,i,stats);
      long double error=std::fabs(real-actual.values[i]);math_sse+=error*error;
      if(error>max_error) {max_error=error;worst=i;}
      max_relative=std::max(max_relative,error/std::max(1.L,std::fabs(real)));
      if(!std::isfinite(actual.values[i])||error>1e-3L*std::max(1.L,std::fabs(real)))++math_bad;
    }
  }
  float rmse=sqrtf(native_sse/nout);need(!std::memcmp(&rmse,&recorded_rmse,4),"native FP32 accumulator RMSE preserved");
  std::printf("actual_validation repeat=%llu outputs=%llu output_observations=%llu all_array_fields=%llu source_bit_mismatch=%llu native_RMSE=%.9g math_checked=%d math_violations=%llu max_abs=%.12Lg max_scaled=%.12Lg worst_index=%llu math_RMSE=%.12Lg tap_checks=%llu partition_errors=%llu bounds_errors=%llu inverse_errors=%llu max_coord_roundoff=%.12Lg floor_crossings=%llu supplemental_tolerance=1e-3*max(1,abs(real)) NOT_native_threshold\n",
    (unsigned long long)header[2],(unsigned long long)nout,(unsigned long long)(header[2]*nout),
    (unsigned long long)observed_fields,(unsigned long long)source_bad,rmse,int(full_math),(unsigned long long)math_bad,
    max_error,max_relative,(unsigned long long)worst,full_math?std::sqrt(math_sse/nout):0.L,
    (unsigned long long)stats.taps,(unsigned long long)stats.partition_errors,(unsigned long long)stats.bounds_errors,
    (unsigned long long)stats.inverse_errors,stats.max_coordinate_error,(unsigned long long)stats.floor_crossings);
  need(!source_bad,"wholeactual sourceCPU bit comparison");
  need(!math_bad&&!stats.partition_errors&&!stats.bounds_errors&&!stats.inverse_errors,"wholeactual independent math/geometry");
  std::printf("accuracy PASS checks=%llu full_math=%d no_GPU_claim\n",(unsigned long long)checks,int(full_math));
}
int main(int argc,char **argv) {
  try {
    if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
    else if(argc==4&&(!std::strcmp(argv[1],"--validate")||!std::strcmp(argv[1],"--ledger")))
      validate(argv[2],argv[3],!std::strcmp(argv[1],"--validate"));
    else {std::fprintf(stderr,"Usage: %s --fixtures | --validate DIR LEDGER | --ledger DIR LEDGER\n",argv[0]);return 1;}
    return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"accuracy FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 3;}
}
