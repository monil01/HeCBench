// Test-only source replay and independently formulated geometry/piecewise math.
// Copyright 2026. Original MiniBUDE-derived controls retain LICENSE.txt.
#include "bude.h"
#include "source_cpu.h"
#include <vector>
#include <array>
#include <string>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <sys/stat.h>

static unsigned long long checks=0,quality_failures=0;
static long double worst_abs=0,worst_scaled=0;
static void require(bool ok,const char *what){++checks;if(!ok)throw std::runtime_error(what);}
static void math_check(long double actual,long double expected,const char *what){
  long double error=fabsl(actual-expected),scaled=error/fmaxl(1,fabsl(expected));
  worst_abs=fmaxl(worst_abs,error);worst_scaled=fmaxl(worst_scaled,scaled);
  ++checks;
  // Fixed runbook accuracy bound declared before running. Never retuned.
  if(!std::isfinite(actual)||!std::isfinite(expected)||scaled>1e-3L){
    if(quality_failures<8)fprintf(stderr,"MATH LIMIT %s actual=%.12Lg expected=%.12Lg abs=%.12Lg scaled=%.12Lg\n",what,actual,expected,error,scaled);
    ++quality_failures;
  }
}
struct Deck {
  std::vector<Atom> ligand,protein;
  std::vector<FFParams> ff;
  std::array<std::vector<float>,6> poses;
  size_t count() const{return poses[0].size();}
};
static size_t binary_size(const std::string &path){
  FILE *f=fopen(path.c_str(),"rb");require(f!=nullptr,"open binary input");
  require(fseek(f,0,SEEK_END)==0,"binary seek");long n=ftell(f);require(n>0,"binary size");
  require(fclose(f)==0,"binary close");return size_t(n);
}
static void read_binary(const std::string &path,void *data,size_t n){
  FILE *f=fopen(path.c_str(),"rb");require(f!=nullptr,"open binary data");
  require(fread(data,1,n,f)==n&&fgetc(f)==EOF&&!ferror(f),"complete binary data");require(fclose(f)==0,"binary close");
}
static void write_binary(const std::string &path,const void *data,size_t n){
  FILE *f=fopen(path.c_str(),"wb");require(f!=nullptr,"open evidence output");
  require(fwrite(data,1,n,f)==n,"write complete evidence");require(fclose(f)==0,"evidence close");
}
static Deck load_deck(const std::string &dir){
  Deck d;size_t n=binary_size(dir+FILE_LIGAND);require(n%sizeof(Atom)==0,"ligand layout");d.ligand.resize(n/sizeof(Atom));read_binary(dir+FILE_LIGAND,d.ligand.data(),n);
  n=binary_size(dir+FILE_PROTEIN);require(n%sizeof(Atom)==0,"protein layout");d.protein.resize(n/sizeof(Atom));read_binary(dir+FILE_PROTEIN,d.protein.data(),n);
  n=binary_size(dir+FILE_FORCEFIELD);require(n%sizeof(FFParams)==0,"FF layout");d.ff.resize(n/sizeof(FFParams));read_binary(dir+FILE_FORCEFIELD,d.ff.data(),n);
  n=binary_size(dir+FILE_POSES);require(n%24==0,"pose SoA layout");std::vector<float> raw(n/4);read_binary(dir+FILE_POSES,raw.data(),n);
  for(size_t k=0;k<6;++k)d.poses[k].assign(raw.begin()+k*(n/24),raw.begin()+(k+1)*(n/24));
  require(!d.ff.empty()&&d.ff.size()<=64,"FF shared bound");
  for(const auto &a:d.ligand)require(a.type>=0&&size_t(a.type)<d.ff.size(),"ligand type");
  for(const auto &a:d.protein)require(a.type>=0&&size_t(a.type)<d.ff.size(),"protein type");
  return d;
}
static std::vector<float> evaluate(const Deck &d,unsigned block,bool source){
  size_t n=d.count(),tile=block*NUM_TD_PER_THREAD,teams=n/tile+(n%tile!=0);
  std::vector<float> output(n+2,NAN);output.front()=123.25f;output.back()=-123.25f;
  if(source)source_cpu(teams,block,d.ff.size(),n,d.ligand.size(),d.protein.size(),d.protein.data(),d.ligand.data(),d.poses[0].data(),d.poses[1].data(),d.poses[2].data(),d.poses[3].data(),d.poses[4].data(),d.poses[5].data(),d.ff.data(),output.data()+1);
  else fasten_main(teams,block,d.ff.size(),n,d.ligand.size(),d.protein.size(),d.protein.data(),d.ligand.data(),d.poses[0].data(),d.poses[1].data(),d.poses[2].data(),d.poses[3].data(),d.poses[4].data(),d.poses[5].data(),d.ff.data(),output.data()+1);
  require(output.front()==123.25f&&output.back()==-123.25f,"output guard words/tails");
  return std::vector<float>(output.begin()+1,output.end()-1);
}
// Independent sequential Rx -> Ry -> Rz rotations, not expanded source matrix.
static void position(const Deck&d,size_t pose,const Atom&a,long double out[3]){
  long double ax=d.poses[0][pose],ay=d.poses[1][pose],az=d.poses[2][pose];
  long double x=a.x,y=a.y*cosl(ax)-a.z*sinl(ax),z=a.y*sinl(ax)+a.z*cosl(ax);
  long double xx=x*cosl(ay)+z*sinl(ay),zz=-x*sinl(ay)+z*cosl(ay);
  out[0]=xx*cosl(az)-y*sinl(az)+d.poses[3][pose];
  out[1]=xx*sinl(az)+y*cosl(az)+d.poses[4][pose];out[2]=zz+d.poses[5][pose];
  long double before=(long double)a.x*a.x+(long double)a.y*a.y+(long double)a.z*a.z;
  long double dx=out[0]-d.poses[3][pose],dy=out[1]-d.poses[4][pose],dz=out[2]-d.poses[5][pose];
  require(fabsl(dx*dx+dy*dy+dz*dz-before)<=1e-12L*fmaxl(1,before),"independent rigid rotation norm");
}
// Independent positive-part finite-range potentials; preserves source-specific
// F/F range, E attraction, asymmetric p.hphb==0 gate and factor one-half.
static long double pair_energy(long double distance,const FFParams &l,const FFParams &p){
  long double radii=(long double)l.radius+p.radius,gap=distance-radii;
  long double steric=76*fmaxl(0,1-distance/radii);
  long double range=(l.hbtype==70&&p.hbtype==70)?4:2;
  long double charge=(long double)l.elsc*p.elsc*fmaxl(0,1-fmaxl(0,gap)/range);
  if(l.hbtype==69||p.hbtype==69)charge=-fabsl(charge);
  long double solvation=0;
  if(p.hphb!=0&&(l.hphb<0||p.hphb<0)){
    long double reach=(l.hphb<0&&p.hphb<0)?5.5L:1.L;
    long double amplitude=(long double)l.hphb+p.hphb;
    if((l.hphb<0&&p.hphb>0)||(p.hphb<0&&l.hphb>0))amplitude=fabsl(l.hphb)+fabsl(p.hphb);
    solvation=amplitude*fmaxl(0,1-fmaxl(0,gap)/reach);
  }
  return (steric+45*charge+solvation)/2;
}
static long double pose_energy(const Deck&d,size_t pose){
  long double energy=0;
  for(const Atom &l:d.ligand){long double v[3];position(d,pose,l,v);
    for(const Atom &p:d.protein){long double x=v[0]-p.x,y=v[1]-p.y,z=v[2]-p.z;
      energy+=pair_energy(sqrtl(x*x+y*y+z*z),d.ff[l.type],d.ff[p.type]);
    }
  }
  return energy;
}
static void compare(const Deck &d,const std::vector<float>&actual,const std::vector<float>&source){
  require(actual.size()==d.count()&&source.size()==d.count(),"energy shape");
  for(size_t i=0;i<d.count();++i){
    require(std::isfinite(actual[i])&&std::memcmp(&actual[i],&source[i],4)==0,"source actual energy bit equality");math_check(actual[i],pose_energy(d,i),"independent pose potential");
    if(d.count()==65536&&(i+1)%8192==0){printf("Actual pose source/math checked %zu/65536 quality_failures=%llu\n",i+1,quality_failures);fflush(stdout);}
  }
}
static Deck tiny(size_t n){
  Deck d;d.ff={{0,1.f,0.f,0.f},{70,1.5f,-1.f,1.f}};d.ligand={{0,0,0,0}};d.protein={{0,0,0,1}};
  for(unsigned k=0;k<6;++k)d.poses[k].resize(n,0);
  return d;
}
static void fixtures(){
  // Known exact steric overlap with no charge/solvation.
  Deck known=tiny(1);known.ff[1].hphb=0;known.ff[1].elsc=0;
  auto result=evaluate(known,4,false);require(result[0]==38.f,"known zero-distance steric38");
  known.poses[3][0]=2.5f;result=evaluate(known,4,false);require(result[0]==0,"known touching spheres zero");
  // All sign/zero desolvation families, E/F charge branches and strict cutoffs.
  const int hb[3]={0,69,70};
  for(int lh:hb)for(int ph:hb)for(int ls=-1;ls<=1;++ls)for(int ps=-1;ps<=1;++ps)for(int q=-1;q<=1;++q){
    Deck d=tiny(20);d.ff[0]={lh,1.f,float(ls),float(q)};d.ff[1]={ph,1.5f,float(ps),1.f};
    const float distances[20]={0,.125f,1,2,2.4999f,2.5f,2.5001f,3,3.4999f,3.5f,3.5001f,4.4999f,4.5f,4.5001f,6.4999f,6.5f,6.5001f,7.9999f,8,8.0001f};
    for(unsigned i=0;i<20;++i)d.poses[3][i]=distances[i];
    compare(d,evaluate(d,7,false),evaluate(d,7,true));
  }
  // Private rotations/translations, every FF slot and nonaligned PPWI/WG tails.
  for(unsigned n:{1U,3U,7U,31U,65U,257U,513U,65536U})for(unsigned block:{1U,4U,7U,32U,256U}){
    Deck d=tiny(n);d.ff.resize(64);
    for(unsigned t=0;t<64;++t)d.ff[t]={int(t%3==0?69:t%3==1?70:0),1.f+t*.01f,float(int(t%3)-1)*.25f,float(int(t%5)-2)*.5f};
    d.ligand={{1,2,3,63},{-.5f,1,-2,1}};d.protein={{0,0,0,62},{1,-3,2,0},{-2,2,1,5}};
    for(unsigned k=0;k<6;++k)for(unsigned i=0;i<n;++i)d.poses[k][i]=float(int((i*13+k*29)%97)-48)*.03125f;
    compare(d,evaluate(d,block,false),evaluate(d,block,true));
  }
  Deck d=tiny(1);d.ligand[0]={1,0,0,0};d.poses[2][0]=float(acosl(-1.L)/2);d.poses[3][0]=2;
  long double pos[3];position(d,0,d.ligand[0],pos);math_check(pos[0],2,"known Rz90 translate x");math_check(pos[1],1,"known Rz90 y");
  for(unsigned bad=0;bad<6;++bad){bool rejected=false;float value=0;try{
    fasten_main(bad==0?0:1,bad==1?0:4,bad==2?65:2,bad==3?0:1,bad==4?0:1,bad==5?0:1,d.protein.data(),d.ligand.data(),&value,&value,&value,&value,&value,&value,d.ff.data(),&value);
  }catch(const std::invalid_argument&){rejected=true;}require(rejected,"invalid geometry rejection");}
  printf("PASS branch/cutoff/geometry/alltypes/tail fixtures PPWI=%d checks=%llu\n",NUM_TD_PER_THREAD,checks);
}
static void write_cli(const std::string &dir){
  require(mkdir(dir.c_str(),0777)==0,"create new CLI fixture directory");Deck d=tiny(5);
  d.ff[1].hphb=0;d.ff[1].elsc=0;
  write_binary(dir+FILE_LIGAND,d.ligand.data(),d.ligand.size()*16);
  write_binary(dir+FILE_PROTEIN,d.protein.data(),d.protein.size()*16);
  write_binary(dir+FILE_FORCEFIELD,d.ff.data(),d.ff.size()*16);
  std::vector<float> raw;for(const auto&p:d.poses)raw.insert(raw.end(),p.begin(),p.end());write_binary(dir+FILE_POSES,raw.data(),raw.size()*4);
  FILE*f=fopen((dir+FILE_REF_ENERGIES).c_str(),"w");require(f!=nullptr,"CLI reference open");for(unsigned i=0;i<5;++i)fprintf(f,"38\n");require(fclose(f)==0,"CLI reference close");
}
int main(int argc,char **argv) try {
  if(argc==3&&!strcmp(argv[1],"--write-cli")){write_cli(argv[2]);return 0;}
  fixtures();
  if(argc==4&&!strcmp(argv[1],"--deck")){
    Deck d=load_deck(argv[2]);printf("Full deck poses=%zu ligand=%zu protein=%zu types=%zu\n",d.count(),d.ligand.size(),d.protein.size(),d.ff.size());fflush(stdout);
    auto actual=evaluate(d,256,false),source=evaluate(d,256,true);
    compare(d,actual,source);write_binary(argv[3],source.data(),source.size()*4);
    printf("PASS complete source-energy file written %s\n",argv[3]);
  }else if(argc==3&&!strcmp(argv[1],"--deck-fixtures")){
    Deck d=load_deck(argv[2]);std::array<std::vector<float>,6> selected;
    for(unsigned k=0;k<6;++k)for(size_t i:{size_t(0),size_t(32768),size_t(65535)})selected[k].push_back(d.poses[k][i]);
    d.poses=selected;compare(d,evaluate(d,7,false),evaluate(d,7,true));
    printf("PASS authentic deck three bounded poses/full%zux%zu molecules (NOT full native)\n",d.ligand.size(),d.protein.size());
  }else if(argc!=1)throw std::runtime_error("Usage: accuracy [--deck path output | --deck-fixtures path | --write-cli path]");
  printf("%s checks=%llu math_quality_failures=%llu worst_abs=%.12Lg worst_scaled=%.12Lg (fixed1e-3*max(1,abs(math)))\n",quality_failures?"FAIL":"PASS",checks,quality_failures,worst_abs,worst_scaled);
  return quality_failures?1:0;
}catch(const std::exception&e){fprintf(stderr,"FAIL accuracy: %s\n",e.what());return 1;}
