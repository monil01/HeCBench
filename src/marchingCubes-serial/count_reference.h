// Untimed dimension-dependent count oracle. Enumerate conventional edge
// endpoints and triangle-table lengths, independently of packed ranks and
// distinctEdgesTable. The source intentionally omits y from its field and
// reverses the x/z edge ownership boundary tests; both are part of its contract.
#ifndef MARCHINGCUBES_COUNT_REFERENCE_H
#define MARCHINGCUBES_COUNT_REFERENCE_H
namespace count_reference {
struct Counts { unsigned blocks1=0, blocks2=0, vertices=0, triangles=0; };
static double field(unsigned size, unsigned x, unsigned z) {
  double a=(double(x)-size/2)*2/size, b=(double(z)-size/2)*2/size;
  return 1-16*a*b*b-4*(a*a+2*b*b);
}
static bool selected(unsigned size, unsigned x, unsigned z,
                     unsigned nx, unsigned nz) {
  double lo=std::numeric_limits<double>::infinity(), hi=-lo;
  for(unsigned k=0;k<nz;++k) for(unsigned i=0;i<nx;++i) {
    double v=field(size,x+i,z+k); lo=std::min(lo,v); hi=std::max(hi,v);
  }
  return lo<=double(-.9f) && hi>=double(-.9f);
}
static Counts counts(unsigned size) {
  Counts result;
  unsigned gx=(size-1)/15, gy=gx, gz=(size-1)/63;
  unsigned total=gx*gy*gz, launched=total/128*128;
  static constexpr unsigned corner[8][3]={
    {0,0,0},{1,0,0},{1,1,0},{0,1,0},
    {0,0,1},{1,0,1},{1,1,1},{0,1,1}};
  for(unsigned id=0;id<launched;++id) {
    unsigned ox=id%gx*15, oz=id/(gx*gy)*63;
    if(!selected(size,ox,oz,16,64))continue;
    ++result.blocks1;
    for(unsigned z=0;z<9;++z) for(unsigned y=0;y<5;++y)
      for(unsigned x=0;x<5;++x) {
        unsigned bx=ox+3*x, bz=oz+7*z;
        if(!selected(size,bx,bz,4,8))continue;
        ++result.blocks2;
        for(unsigned k=0;k<8;++k) for(unsigned j=0;j<4;++j)
          for(unsigned i=0;i<4;++i) {
            double v0=field(size,bx+i,bz+k);
            for(unsigned axis=0;axis<3;++axis) {
              if((axis==0&&k==7)||(axis==1&&j==3)||(axis==2&&i==3))continue;
              double v1=field(size,bx+i+(axis==0),bz+k+(axis==2));
              result.vertices+=(v0<double(-.9f))!=(v1<double(-.9f));
            }
            if(i<3&&j<3&&k<7) {
              unsigned c=0;
              for(unsigned n=0;n<8;++n)
                if(field(size,bx+i+corner[n][0],bz+k+corner[n][2])<double(-.9f))c|=1u<<n;
              unsigned length=0;
              while(length<16&&triTable[16*c+length]>=0)++length;
              result.triangles+=length/3;
            }
          }
      }
  }
  return result;
}
}
#endif
