#define main particles_unused_main
#include "main.cpp"
#undef main
#include "particles.cpp"
#include "source_cpu.h"
#include <algorithm>
#include <cstring>
#include <cstdint>

static size_t checks;
static long double worst;
static void require(bool ok,const char* label) {
  ++checks;if (!ok) {fprintf(stderr,"ACCURACY FAIL %s check=%zu\n",label,checks);exit(1);}
}
static void near(long double a,long double b,const char* label,long double tol=1e-3L) {
  long double err=fabsl(a-b)/std::max(1.L,fabsl(b));worst=std::max(worst,err);
  require(std::isfinite(a)&&std::isfinite(b)&&err<=tol,label);
}
static void exact(const void* a,const void* b,size_t bytes,const char* label) {
  const unsigned char* x=(const unsigned char*)a;const unsigned char* y=(const unsigned char*)b;
  for (size_t i=0;i<bytes;++i) require(x[i]==y[i],label);
}
static simParams_t params() {
  source_cpu::simParams_t src=source_cpu::standard_params();simParams_t p;
  static_assert(sizeof(p)==sizeof(src),"source scalar ABI");memcpy(&p,&src,sizeof(p));return p;
}

static void sorting() {
  uint32_t seed=123;
  for (unsigned length: {2u,4u,8u,16u,64u,256u,512u,1024u,2048u,16384u})
    for (unsigned dir=0;dir<2;++dir) for (unsigned kind=0;kind<4;++kind) {
      unsigned batch=length<512?512/length:1,total=batch*length;
      std::vector<unsigned> keys(total),values(total),expected(total),expectedValues(total),original(total);
      for (unsigned i=0;i<total;++i) {
        seed=seed*1664525u+1013904223u;
        keys[i]=kind==0?seed:kind==1?7u:kind==2?i%5:total-i;
        values[i]=i;original[i]=keys[i];
      }
      expected=keys;expectedValues=values;
      bitonicSort(keys.data(),values.data(),keys.data(),values.data(),batch,length,dir);
      source_cpu::bitonicSort(expected.data(),expectedValues.data(),expected.data(),expectedValues.data(),batch,length,dir);
      if (memcmp(values.data(),expectedValues.data(),total*4))
        fprintf(stderr,"SOURCE TIE DIAGNOSTIC length=%u dir=%u fixture=%u\n",length,dir,kind);
      exact(keys.data(),expected.data(),total*4,"all bitonic source keys");
      exact(values.data(),expectedValues.data(),total*4,"all bitonic source tie values");
      std::vector<unsigned char> seen(total,0);
      for (unsigned i=0;i<total;++i) {
        require(values[i]<total&&!seen[values[i]],"bitonic bijective multiset ids");seen[values[i]]=1;
        require(keys[i]==original[values[i]],"bitonic key/value pairing");
        if (i%length) require(dir?keys[i]>=keys[i-1]:keys[i]<=keys[i-1],"independent ordered keys");
        require(values[i]/length==i/length,"batch boundaries");
      }
    }
  printf("all local/global/local bitonic stages, bothdirs, equal ties and multisets PASS\n");
}

static void force_math(const float4& a,const float4& b,const float4& va,const float4& vb,
                       long double ra,long double rb,const simParams_t& p,long double out[3]) {
  long double d[3]={(long double)b.x-a.x,(long double)b.y-a.y,(long double)b.z-a.z};
  long double u[3]={(long double)vb.x-va.x,(long double)vb.y-va.y,(long double)vb.z-va.z};
  long double distance=sqrtl(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
  out[0]=out[1]=out[2]=0;
  if (distance>=ra+rb) return;
  long double radial=(u[0]*d[0]+u[1]*d[1]+u[2]*d[2])/distance;
  for (int c=0;c<3;++c) {
    long double normal=d[c]/distance;
    out[c]=-(long double)p.spring*(ra+rb-distance)*normal+(long double)p.damping*u[c]+
      (long double)p.shear*(u[c]-radial*normal)+(long double)p.attraction*d[c];
  }
}
static void physics() {
  simParams_t p=params();p.attraction=.01f;
  float4 a={0,0,0,1},b={.04f,0,0,1},va={.01f,.03f,0,0},vb={-.02f,-.01f,.02f,0};
  float4 f=collideSpheres(a,b,va,vb,p.particleRadius,p.particleRadius,p.spring,p.damping,p.shear,p.attraction);
  long double expected[3];force_math(a,b,va,vb,p.particleRadius,p.particleRadius,p,expected);
  near(f.x,expected[0],"independent spring/radial/attraction");near(f.y,expected[1],"independent shear/damping");near(f.z,expected[2],"independent tangential z");
  float4 reverse=collideSpheres(b,a,vb,va,p.particleRadius,p.particleRadius,p.spring,p.damping,p.shear,p.attraction);
  near(f.x+reverse.x,0,"pair antisymmetry x");near(f.y+reverse.y,0,"pair antisymmetry y");near(f.z+reverse.z,0,"pair antisymmetry z");
  float4 contact=collideSpheres(a,{.25f,0,0,1},va,vb,.125f,.125f,.5f,.02f,.1f,0);
  require(contact.x==0&&contact.y==0&&contact.z==0,"strict contact boundary noforce");
  float4 singular=collideSpheres(a,a,va,vb,.125f,.125f,.5f,.02f,.1f,0);
  require(!isfinite(singular.x),"source coincident-particle singularity not epsilon-fixed");
  // Actual collision wrapper, unequal cursor radius, no other-particle force.
  simParams_t cursorParams=p;cursorParams.colliderPos={.1f,0.f,0.f};
  float4 cursorPos[1]={{0,0,0,1}},cursorVel[1]={{.01f,.02f,.03f,0}},cursorOut[1];
  unsigned oneIndex[1]={0};std::vector<unsigned> cs(p.numCells,0xffffffffU),ce(p.numCells,0x76543210);
  unsigned cell=getGridHash(getGridPos(cursorPos[0],p),p);cs[cell]=0;ce[cell]=1;
  collide(cursorOut,cursorPos,cursorVel,oneIndex,cs.data(),ce.data(),cursorParams,1,p.numCells);
  force_math(cursorPos[0],{.1f,0,0,1},cursorVel[0],{0,0,0,0},p.particleRadius,p.colliderRadius,cursorParams,expected);
  near(cursorOut[0].x,.01f+expected[0],"independent unequal-radius cursor force x");
  near(cursorOut[0].y,.02f+expected[1],"independent cursor damping/shear y");
  near(cursorOut[0].z,.03f+expected[2],"independent cursor damping/shear z");
  for (unsigned N: {1u,3u,63u,64u,65u}) {
    std::vector<float4> pos(N),vel(N);std::vector<float4> oldp(N),oldv(N);
    for (unsigned i=0;i<N;++i) {
      pos[i]={i%2?.97f:-.97f,i%3?.97f:-.97f,i%5?.97f:-.97f,42.f};
      vel[i]={i%2?.1f:-.1f,i%3?.1f:-.1f,i%5?.1f:-.1f,8.f};
    }
    oldp=pos;oldv=vel;integrateSystem(pos.data(),vel.data(),p,.5f,N);
    for (unsigned i=0;i<N;++i) {
      float input[3]={oldp[i].x,oldp[i].y,oldp[i].z},v[3]={oldv[i].x,oldv[i].y,oldv[i].z};
      float g[3]={p.gravity.x,p.gravity.y,p.gravity.z};
      float actualP[3]={pos[i].x,pos[i].y,pos[i].z},actualV[3]={vel[i].x,vel[i].y,vel[i].z};
      for (int c=0;c<3;++c) {
        long double speed=((long double)v[c]+g[c]*.5L)*p.globalDamping;
        long double coordinate=input[c]+speed*.5L;
        long double lower=-1.L+p.particleRadius,upper=1.L-p.particleRadius;
        if (coordinate<lower) {coordinate=lower;speed*=p.boundaryDamping;}
        if (coordinate>upper) {coordinate=upper;speed*=p.boundaryDamping;}
        near(actualP[c],coordinate,"known Euler/boundary position");near(actualV[c],speed,"known boundary reflected velocity");
      }
      require(pos[i].w==1&&vel[i].w==0,"homogeneous components reset");
    }
  }
  for (int x=-130;x<=130;++x) for (int y=-3;y<=3;++y) {
    int z=17-y;
    unsigned expectedHash=unsigned(((z%64+64)%64)*64*64+((y%64+64)%64)*64+(x%64+64)%64);
    require(getGridHash({x,y,z,0},p)==expectedHash,"independent modulo wrapped hash");
  }
  for (float x: {-1.5f,-1.f,0.f,1.f,1.5f}) {
    float4 pos={x,nextafterf(x,-INFINITY),nextafterf(x,INFINITY),1};
    int4 grid=getGridPos(pos,p);float components[3]={pos.x,pos.y,pos.z},origin[3]={p.worldOrigin.x,p.worldOrigin.y,p.worldOrigin.z};
    int got[3]={grid.x,grid.y,grid.z};
    for (int c=0;c<3;++c) {
      float quotient=(components[c]-origin[c])/p.cellSize.x;
      int trunc=(int)quotient;int floorExpected=trunc-(quotient<trunc);
      require(got[c]==floorExpected,"literal FP32 quotient negativefloor/boundaries");
    }
  }
}

static void reorder_tails() {
  simParams_t p=params();unsigned C=p.numCells;
  for (unsigned N: {1u,3u,63u,64u,65u,127u}) for (unsigned fixture=0;fixture<3;++fixture) {
    std::vector<float4> pos(N),vel(N),rp(N),rv(N);
    std::vector<unsigned> hash(N),index(N),start(C,17),end(C,0x13579bdf),expectedStart(C,0xffffffffU),expectedEnd(C,0x13579bdf);
    for (unsigned i=0;i<N;++i) {
      pos[i]={(float)i,-(float)i,.125f*i,1};vel[i]={.2f*i,.3f*i,-.1f*i,0};
      hash[i]=fixture==0?7:fixture==1?(i<64?7:3):(N-i)/3;
      index[i]=N-1-i;
    }
    findCellBoundsAndReorder(start.data(),end.data(),rp.data(),rv.data(),hash.data(),index.data(),pos.data(),vel.data(),N,C);
    for (unsigned i=0;i<N;++i) {
      if (expectedStart[hash[i]]==0xffffffffU) expectedStart[hash[i]]=i;
      expectedEnd[hash[i]]=i+1;
      exact(rp.data()+i,pos.data()+index[i],16,"independent tail reordering position");
      exact(rv.data()+i,vel.data()+index[i],16,"independent tail reordering velocity");
    }
    exact(start.data(),expectedStart.data(),C*4,"independent all range starts team/tail");
    exact(end.data(),expectedEnd.data(),C*4,"independent all range ends team/tail");
  }
  unsigned guarded[5]={1,2,3,4,5};memSet(guarded+1,0xabcdef,3);
  require(guarded[0]==1&&guarded[4]==5&&guarded[1]==0xabcdef&&guarded[2]==0xabcdef&&guarded[3]==0xabcdef,"memset logical tail/guards");
}

static void pipeline(unsigned N,unsigned steps,bool source_seed) {
  simParams_t p=params();source_cpu::simParams_t sp;memcpy(&sp,&p,sizeof(p));sp.numBodies=p.numBodies=N;
  unsigned C=p.numCells;
  std::vector<float4> pos(N),vel(N),rp(N),rv(N);
  std::vector<source_cpu::float4> ep(N),ev(N),erp(N),erv(N);
  std::vector<unsigned> hash(N),index(N),start(C),end(C,0x13579bdf),eh(N),ei(N),es(C),ee(C,0x13579bdf);
  if (source_seed) {
    initGrid((float*)pos.data(),(float*)vel.data(),p.particleRadius,p.particleRadius*2.f,N);
    int next=rand();
    source_cpu::initGrid((float*)ep.data(),(float*)ev.data(),p.particleRadius,p.particleRadius*2.f,N);
    require(next==rand(),"actual source RNG consumption/seed");
    srand(1973);for (unsigned i=0;i<3*N;++i) (void)rand();
    require(next==rand(),"independent exact3rand draws per logical particle");
  } else {
    for (unsigned i=0;i<N;++i) {
      pos[i]={-.2f+.02f*(i%4),-.2f+.02f*((i/4)%4),-.2f+.02f*(i/16),1.f};
      vel[i]={.001f*(i%3),-.002f*(i%5),.001f*(i%7),0};
    }
    memcpy(ep.data(),pos.data(),N*16);memcpy(ev.data(),vel.data(),N*16);
  }
  exact(pos.data(),ep.data(),N*16,"source complete initial position");exact(vel.data(),ev.data(),N*16,"source complete initial velocity");
  for (unsigned step=0;step<steps;++step) {
    integrateSystem(pos.data(),vel.data(),p,timestep,N);source_cpu::integrateSystem(ep.data(),ev.data(),sp,timestep,N);
    exact(pos.data(),ep.data(),N*16,"all source integrated position");exact(vel.data(),ev.data(),N*16,"all source integrated velocity");
    calcHash(hash.data(),index.data(),pos.data(),p,N);source_cpu::calcHash(eh.data(),ei.data(),ep.data(),sp,N);
    exact(hash.data(),eh.data(),N*4,"all source unsorted hash");exact(index.data(),ei.data(),N*4,"all source identityindex");
    bitonicSort(hash.data(),index.data(),hash.data(),index.data(),1,N,0);
    source_cpu::bitonicSort(eh.data(),ei.data(),eh.data(),ei.data(),1,N,0);
    exact(hash.data(),eh.data(),N*4,"all source sorted hash");exact(index.data(),ei.data(),N*4,"all source sorted tie index");
    findCellBoundsAndReorder(start.data(),end.data(),rp.data(),rv.data(),hash.data(),index.data(),pos.data(),vel.data(),N,C);
    source_cpu::reorder(es.data(),ee.data(),erp.data(),erv.data(),eh.data(),ei.data(),ep.data(),ev.data(),N,C);
    exact(start.data(),es.data(),C*4,"all source cell starts including empty");
    exact(end.data(),ee.data(),C*4,"all source cell ends/stale untouched values");
    exact(rp.data(),erp.data(),N*16,"all source reordered position");exact(rv.data(),erv.data(),N*16,"all source reordered velocity");
    // Mathematically separate all-pairs oracle for small clustered fixtures.
    std::vector<long double> mathematical;
    if (!source_seed) {
      mathematical.assign(N*3,0);
      for (unsigned i=0;i<N;++i) {
        long double sum[3]={0,0,0};
        for (unsigned j=0;j<N;++j) if (i!=j) {
          long double f[3];force_math(rp[i],rp[j],rv[i],rv[j],p.particleRadius,p.particleRadius,p,f);
          for (int c=0;c<3;++c) sum[c]+=f[c];
        }
        long double cursor[3];force_math(rp[i],{p.colliderPos.x,p.colliderPos.y,p.colliderPos.z,1},rv[i],{0,0,0,0},p.particleRadius,p.colliderRadius,p,cursor);
        float v[3]={rv[i].x,rv[i].y,rv[i].z};
        for (int c=0;c<3;++c) mathematical[index[i]*3+c]=v[c]+sum[c]+cursor[c];
      }
    }
    collide(vel.data(),rp.data(),rv.data(),index.data(),start.data(),end.data(),p,N,C);
    source_cpu::collide(ev.data(),erp.data(),erv.data(),ei.data(),es.data(),ee.data(),sp,N,C);
    exact(vel.data(),ev.data(),N*16,"all source collided state");
    for (unsigned i=0;i<N;++i) {
      require(isfinite(pos[i].x)&&isfinite(pos[i].y)&&isfinite(pos[i].z)&&isfinite(vel[i].x)&&isfinite(vel[i].y)&&isfinite(vel[i].z),"finite known trajectory");
      if (!source_seed) {near(vel[i].x,mathematical[i*3],"independent allpairs collision x");near(vel[i].y,mathematical[i*3+1],"independent allpairs collision y");near(vel[i].z,mathematical[i*3+2],"independent allpairs collision z");}
    }
  }
  printf("All-phase/state source exact and independent physics N=%u steps=%u source_seed=%d PASS\n",N,steps,source_seed);
}
int main() {
  sorting();physics();reorder_tails();pipeline(512,8,true);pipeline(16384,128,true);pipeline(512,3,false);
  printf("ACCURACY PASS checks=%zu max_scaled_math=%.10Lg\n",checks,worst);
}
