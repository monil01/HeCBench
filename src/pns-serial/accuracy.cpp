// Independent mathematical and mechanically lifted original-source tests.
#define PNS_NO_MAIN
#include "main.cpp"
#include <algorithm>
#include <cstring>
#include <random>
#include "source_phase.hpp"

static void require(bool ok,const char* what) {
  if(!ok)throw std::runtime_error(what);
}
static bool same(float a,float b) {return std::memcmp(&a,&b,4)==0;}
static uint32 untemper(uint32 x) {
  uint32 y=x;
  for(int i=0;i<3;++i)y=x^(y>>18);
  x=y;for(int i=0;i<3;++i)y=x^((y<<15)&0xefc60000U);
  x=y;for(int i=0;i<5;++i)y=x^((y<<7)&0x9d2c5680U);
  x=y;for(int i=0;i<4;++i)y=x^(y>>11);
  return y;
}
static void rng_tests() {
  uint32 seeds[]={0,1,5489,0xffffffffU,0x80000000U,uint32(5489)*uint32(928213)};
  for(uint32 seed:seeds) {
    uint32 a[624],b[624];RandomInit(a,seed);source_phase::init(b,seed);
    require(!std::memcmp(a,b,sizeof(a)),"source RNG seed");
    std::mt19937 mathematical(seed); // TEST ONLY, output is independently untempered.
    for(int round=0;round<400;++round) {
      BRandom(a);source_phase::random(b);
      require(!std::memcmp(a,b,sizeof(a)),"all source RNG phases");
      for(int i=0;i<624;++i)require(a[i]==untemper(mathematical()),"independent untempered MT19937");
    }
  }
  std::puts("PASS RNG all624words x400cycles x6seeds; original barriers and independent MT inverse-tempering");
}

// Different incidence/event formulation: derive four arcs by row parity and
// two source-neighbor dependencies; work with int marks, not production structs.
static void math_fire(std::vector<unsigned char>& bytes,std::vector<int>& tags,
                      const int* chosen,int count,int stamp,int n) {
  std::vector<int> from(count*2),to(count*2),saved(count*2),enabled(count);
  int rows=2*n;
  for(int event=0;event<count;++event) {
    int row=chosen[event]/n,col=chosen[event]%n;
    int shifted=(col+(row%2))%n;
    from[2*event]=((row+rows-1)%rows)*n+shifted;
    from[2*event+1]=row*n+col;
    to[2*event]=((row+1)%rows)*n+shifted;
    to[2*event+1]=row*n+(col+1)%n;
    for(int arc=0;arc<2;++arc) {
      int raw=bytes[from[2*event+arc]];
      saved[2*event+arc]=raw<128?raw:raw-256;
    }
    enabled[event]=saved[2*event]>0&&saved[2*event+1]>0;
    if(enabled[event])tags[chosen[event]]=stamp;
  }
  for(int event=0;event<count;++event) {
    int row=chosen[event]/n,col=chosen[event]%n,shifted=(col+row%2)%n;
    int neighbor=((row+1)%rows)*n+(shifted+n-1)%n;
    enabled[event]=enabled[event]&&((stamp%2==row%2)||
      (tags[from[2*event]]!=stamp&&tags[neighbor]!=stamp));
  }
  for(int event=0;event<count;++event)if(enabled[event])
    for(int arc=0;arc<2;++arc)bytes[from[2*event+arc]]=static_cast<unsigned char>(saved[2*event+arc]-1);
  for(int event=0;event<count;++event)if(enabled[event])
    for(int arc=0;arc<2;++arc)bytes[to[2*event+arc]]=static_cast<unsigned char>(bytes[to[2*event+arc]]+1);
}
static int population(const std::vector<unsigned char>& x) {
  int sum=0;for(unsigned char v:x)sum+=v;return sum;
}
static void transition_tests() {
  int n=4,count=32;
  int selected[256]={};
  for(int row=0;row<8;++row)for(int col=0;col<4;++col)for(int parity=0;parity<2;++parity) {
    std::vector<unsigned char>a(count,1),b=a,c=a;
    std::vector<int> ta(count),tb(count),tc(count);
    selected[0]=row*n+col;
    fire_transition(a.data(),ta.data(),selected,7+parity,n,1);
    math_fire(b,tb,selected,1,7+parity,n);
    source_phase::fire(c.data(),tc.data(),selected,7+parity,n,1);
    require(a==b&&a==c&&ta==tb&&ta==tc,"single source/math transition");
    require(population(a)==count,"single firing conserves two-input two-output tokens");
    std::vector<unsigned char> expected(count,1);
    int shifted=(col+(row%2))%n;
    --expected[((row+7)%8)*n+shifted];--expected[row*n+col];
    ++expected[((row+1)%8)*n+shifted];++expected[row*n+(col+1)%n];
    require(a==expected,"known toroidal transition arcs");
  }
  // Disabled transition, signed-byte enabling, parity conflict, duplicate source
  // race, positive-byte overflow and active112 tail all exercised explicitly.
  for(int mode=0;mode<12;++mode)for(int active: {1,2,112,256}) {
    std::vector<unsigned char>a(count,mode==1?0:mode==2?128:mode==3?255:mode==4?127:1),b=a,c=a;
    std::vector<int>ta(count),tb(count),tc(count);
    for(int lane=0;lane<active;++lane)
      selected[lane]=mode==5?4:mode==6?lane%2*4:(lane*13+mode*7)%count;
    int before=population(a);
    fire_transition(a.data(),ta.data(),selected,7+mode%2,n,active);
    math_fire(b,tb,selected,active,7+mode%2,n);
    source_phase::fire(c.data(),tc.data(),selected,7+mode%2,n,active);
    require(a==b&&a==c&&ta==tb&&ta==tc,"source/math full simultaneous transition group");
    if(mode>=1&&mode<=3)require(population(a)==before,"disabled/signed-byte group unchanged");
    if(mode==5&&active==2)require(population(a)==before+2,"documented duplicate snapshot-write race nonconservation");
  }
  std::puts("PASS known arcs/conservation/disabled/signedbyte/conflicts/duplicates/wrap/112tail independent and source phases");
}
static void reward_tests() {
  for(int n:{2,4,22,24,32,64,128})for(int mode=0;mode<5;++mode) {
    int count=2*n*n;
    std::vector<unsigned char>x(count);
    unsigned long long squares=0;int mx=0;
    for(int p=0;p<count;++p) {
      x[p]=mode==0?1:mode==1?0:mode==2?255:mode==3?(p*73+17)%256:(p==count-1?127:0);
      squares+=unsigned(x[p])*unsigned(x[p]);if(mx<x[p])mx=x[p];
    }
    float a,b;int ma,mb;compute_reward_stat(x.data(),count,a,ma);
    source_phase::reward(x.data(),count,b,mb);
    require(same(a,b)&&ma==mb,"full source FP32 packed lane reward and 8stage reduction");
    // These fixture sums per tree are integer-exact or uniform power-of-two
    // distributions; long-double closed-form is a genuinely separate oracle.
    long double exact=static_cast<long double>(squares)/count-1;
    require(std::fabs(static_cast<long double>(a)-exact)<=0.01L&&ma==mx,"independent reward moments/max");
  }
  std::puts("PASS packed reward all lanes/tree vs source and independent integer square moments");
}

static void trajectories() {
  int cases=0;
  for(int n:{2,4,22,24,32,64})for(int steps:{1,312,313,1000,100000})
    for(uint32 seed:{uint32(5489),uint32(0),uint32(0xffffffffU),uint32(5489)*uint32(928213)}) {
      int count=2*n*n;
      uint32 a[624],b[624];std::vector<unsigned char>pa(count),pb(count,1);
      std::vector<int>ca(count),cb(count);
      initialize_grid(a,pa.data(),ca.data(),count,seed);source_phase::init(b,seed);
      require(pa==pb,"all source initialization lanes");
      for(int step=0;step<steps;step+=312) {
        BRandom(a);source_phase::random(b);
        require(!std::memcmp(a,b,sizeof(a)),"trajectory MT whole state");
        int chosen[256];int base=0;
        for(int group=0;group<3;++group) {
          int active=group==2?112:256;
          for(int lane=0;lane<active;++lane)chosen[lane]=a[base+lane]%count;
          int stamp=step+(group==0?7:group==1?11:13);
          fire_transition(pa.data(),ca.data(),chosen,stamp,n,active);
          source_phase::fire(pb.data(),cb.data(),chosen,stamp,n,active);
          require(pa==pb&&ca==cb,"EVERY source phase full place/conflict arrays");
          base+=256;
        }
      }
      float va,vb;int ma,mb;compute_reward_stat(pa.data(),count,va,ma);
      source_phase::reward(pb.data(),count,vb,mb);
      require(same(va,vb)&&ma==mb,"full source trajectory reward");
      // Also exercise actual complete production trajectory controller separately.
      std::vector<unsigned char>pc(count);std::vector<int>cc(count);float vc;int mc;
      PetrinetKernel(pc.data(),cc.data(),vc,mc,n,steps,seed);
      require(pc==pa&&cc==ca&&same(vc,va)&&mc==ma,"complete production controller vs stepped source model");
      ++cases;
    }
  std::printf("PASS %d full trajectory source comparisons; EVERY MT/place/conflict group and reward, original S100000 included\n",cases);
}
static void host_tests() {
  float vars[]={0,1,2,3};int maxs[]={1,2,3,4};float r[4];
  compute_statistics(vars,maxs,4,r);
  require(r[0]==1.5f&&r[1]==1.25f&&r[2]==2.5f&&r[3]==1.25f,"independent analytic host population moments");
  // Batch seeds must use local team IDs; seed uint32 wrap later in standard.
  require(MAX_DEVICE_MEM/(968*5+8)==154702,"original standard batch geometry");
  uint32 last=uint32(5489)*uint32(928213);
  require(last==799993861U,"standard final batch explicit uint32 seed");
  std::puts("PASS independent analytic mean/variance and full standard batch/seed math");
}
static void source_native(int n,int steps,int t,const char* output) {
  int count=2*n*n,batch_size=MAX_DEVICE_MEM/(count*5+8);
  std::vector<unsigned char>places(count);
  std::vector<int>all_conflict(size_t(count)*std::min(batch_size,t)),maxs(t);
  std::vector<float>vars(t);
  for(int offset=0;offset<t;) {
    int batch=std::min(batch_size,t-offset);
    for(int team=0;team<batch;++team) {
      std::fill(places.begin(),places.end(),1);
      int* conflict=all_conflict.data()+size_t(team)*count;
      uint32 mt[624];source_phase::init(mt,uint32(5489)*uint32(offset+1)+uint32(team));
      for(int step=0;step<steps;step+=312) {
        source_phase::random(mt);
        for(int group=0;group<3;++group) {
          int active=group==2?112:256,chosen[256];
          for(int lane=0;lane<active;++lane)chosen[lane]=mt[group*256+lane]%count;
          source_phase::fire(places.data(),conflict,chosen,
                            step+(group==0?7:group==1?11:13),n,active);
        }
      }
      source_phase::reward(places.data(),count,vars[offset+team],maxs[offset+team]);
    }
    offset+=batch;
  }
  float r[4];source_phase::statistics(vars.data(),maxs.data(),t,r);
  std::printf("petri N=%d S=%d T=%d\n",n,steps,t);
  std::printf("mean_vars: %f    var_vars: %f\n",r[0],r[1]);
  std::printf("mean_maxs: %f    var_maxs: %f\n",r[2],r[3]);
  FILE* f=std::fopen(output,"wb");require(f,"source output open");
  bool ok=std::fwrite(vars.data(),4,t,f)==size_t(t);
  ok=std::fwrite(maxs.data(),4,t,f)==size_t(t)&&ok;
  require(std::fclose(f)==0&&ok,"source output write");
}
static void standard_samples(const char* path) {
  FILE* file=std::fopen(path,"rb");require(file,"full standard arrays open");
  require(std::fseek(file,0,SEEK_END)==0&&std::ftell(file)==8000000,"full original standard arrays size");
  int checked=0;
  for(int team:{0,1,111,255,71787,71788,154701}) {
    std::vector<unsigned char>places(968);
    std::vector<int>conflict(968);
    for(int offset=0;offset+team<1000000;offset+=154702) {
      std::fill(places.begin(),places.end(),1);
      uint32 mt[624];source_phase::init(mt,uint32(5489)*uint32(offset+1)+uint32(team));
      for(int step=0;step<100000;step+=312) {
        source_phase::random(mt);
        for(int group=0;group<3;++group) {
          int active=group==2?112:256,chosen[256];
          for(int lane=0;lane<active;++lane)chosen[lane]=mt[group*256+lane]%968;
          source_phase::fire(places.data(),conflict.data(),chosen,
                            step+(group==0?7:group==1?11:13),22,active);
        }
      }
      float expected,actual;int mx,actual_mx;
      source_phase::reward(places.data(),968,expected,mx);
      require(std::fseek(file,4L*(offset+team),SEEK_SET)==0&&std::fread(&actual,4,1,file)==1,"full reward read");
      require(std::fseek(file,4000000L+4L*(offset+team),SEEK_SET)==0&&std::fread(&actual_mx,4,1,file)==1,"full maximum read");
      require(same(expected,actual)&&mx==actual_mx,"full standard source sample with all earlier batch stamp history");
      ++checked;
    }
  }
  require(std::fclose(file)==0,"full standard arrays close");
  std::printf("PASS %d original-standard source samples covering every batch/seed wrap/tail with persistent conflicts\n",checked);
}
int main(int argc,char** argv) try {
  if(argc==3&&std::strcmp(argv[1],"standard")==0) {standard_samples(argv[2]);return 0;}
  if(argc==6&&std::strcmp(argv[1],"native")==0) {
    source_native(positive_int(argv[2]),positive_int(argv[3]),positive_int(argv[4]),argv[5]);return 0;
  }
  require(argc==1,"accuracy CLI");
  rng_tests();transition_tests();reward_tests();trajectories();host_tests();
  std::puts("PASS complete PNS source-phase and independent mathematical accuracy");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
