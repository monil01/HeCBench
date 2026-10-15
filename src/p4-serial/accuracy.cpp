#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "params.h"
#include "kernel.h"
#include "validation.h"
static double max_geometry=0,max_score=0;static size_t ambiguous_classes=0;
static void need(bool ok,const char* why){if(!ok){fprintf(stderr,"FAIL: %s\n",why);exit(1);}}
static unsigned bits(float f){unsigned value;memcpy(&value,&f,4);return value;}
static bool finite(float f){return (bits(f)&0x7f800000u)!=0x7f800000u;}
static void exact(const void* a,const void* b,size_t bytes,const char* why){need(memcmp(a,b,bytes)==0,why);}
static Geometry geometry(const Params& p){return {p.feature_x_size,p.feature_y_size,p.num_anchors,p.num_classes,p.num_box_values,p.min_x_range,p.max_x_range,p.min_y_range,p.max_y_range,p.score_thresh,p.dir_offset};}
static int run(const Geometry& g,const float* c,float* b,const float* d,const float* a,const float* h,float* out,float* score) {
  int counter=0;
  postprocess(c,b,d,a,h,out,score,&counter,g.minx,g.maxx,g.miny,g.maxy,g.x,g.y,g.anchors,g.classes,g.values,g.threshold,g.offset);
  return counter;
}
static void compare_source(const Geometry& g,const std::vector<float>& cls,const std::vector<float>& seed,const std::vector<float>& dirs,
                           const float* anchors,const float* bottoms,bool require_physical=true) {
  const int n=g.x*g.y*g.anchors;
  std::vector<float> work=seed,source=seed,records(n*9,-777),expected(n*9,-777),scores(n,-777),expected_scores(n,-777);
  int actual=run(g,cls.data(),work.data(),dirs.data(),anchors,bottoms,records.data(),scores.data());
  int count=original_reference(g,cls.data(),source.data(),dirs.data(),anchors,bottoms,expected.data(),expected_scores.data());
  need(actual==count,"all source selected records/counter exact");
  exact(work.data(),source.data(),work.size()*4,"all source in-place decoded boxes bitexact");
  exact(records.data(),expected.data(),count*9*4,"all source canonical records bitexact");
  exact(scores.data(),expected_scores.data(),count*4,"all source scores bitexact");
  for(int i=count;i<n;++i)need(scores[i]==-777,"unselected output tail untouched, not fake initialized expected");
  if(!require_physical)return;
  int at=0;
  for(int location=0;location<g.x*g.y;++location)for(int anchor=0;anchor<g.anchors;++anchor) {
    MathRecord model={};independent_record(g,location,anchor,cls.data(),seed.data(),dirs.data(),anchors,bottoms,model);
    // Fixture margins/exact zero score make acceptance unambiguous, except
    // explicit ULP-threshold tests handled separately with exact known scores.
    int index=(location*g.anchors+anchor)*g.values;
    bool selected=at<count && int(records[at*9+8])==index;
    if(std::fabs(model.score-g.threshold)>1e-6)need(selected==model.accepted,"independent threshold/selection math");
    if(!selected)continue;
    need(finite(scores[at]),"finite native-domain score");
    max_score=std::fmax(max_score,std::fabs(scores[at]-model.score));
    need(std::fabs(scores[at]-model.score)<1e-6,"independent stable sigmoid original1e-6score bound");
    int chosen=int(records[at*9+7]);need(chosen>=0 && chosen<g.classes,"class range");
    need(model.score-model.probabilities[chosen]<1e-6,"class is independent maximum within original source score rounding");
    if(chosen!=model.cls)++ambiguous_classes;
    for(int field=0;field<7;++field) {
      float value=records[at*9+field];need(finite(value),"finite ordinary geometry");
      double error=std::fabs(value-model.value[field]);max_geometry=std::fmax(max_geometry,error);
      need(error<=1e-3,"independent center/dim/angle original1e-3 geometry bound");
    }
    ++at;
  }
  need(at==count,"independent complete output record coverage");
}
static void known_fixtures() {
  Params p;Geometry g={2,2,1,3,7,0,10,-2,2,.5f,p.dir_offset};
  std::vector<float> cls(12,0),seed(28,0),dirs(8,0),out(36),score(4);
  int count=run(g,cls.data(),seed.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,out.data(),score.data());
  need(count==4,"inclusive threshold exactsigmoid0=.5");
  for(int i=0;i<4;++i){need(score[i]==.5f && out[i*9+7]==0 && out[i*9+8]==i*7,"class ties choose first and canonicalatomic order");need(out[i*9+6]>=p.dir_offset+float(M_PI),"direction tie chooses bin1");}
  need(std::fabs(out[0])<1e-6 && std::fabs(out[1]+2)<1e-6 && std::fabs(out[9]-10)<1e-6 && std::fabs(out[19]-2)<1e-6,"known grid corner centers");
  g.threshold=std::nextafter(.5f,1.f);seed.assign(28,0);count=run(g,cls.data(),seed.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,out.data(),score.data());need(count==0,"threshold nextULP aboveexactscore rejects");
  g.threshold=std::nextafter(.5f,0.f);count=run(g,cls.data(),seed.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,out.data(),score.data());need(count==4,"threshold nextULP belowexactscore selects");
  // Direct kernel WITHOUT driver transfer really is cumulative: do not hide
  // overflow. The original accelerator driver DOES transfer a fresh seed.
  g.threshold=.1f;std::vector<float> cumulative(28,0),fresh(28,0);
  for(int rep=0;rep<5;++rep)run(g,cls.data(),cumulative.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,out.data(),score.data());
  size_t nonfinite=0;for(float v:cumulative)nonfinite+=!finite(v);
  need(nonfinite>0,"document cumulative direct-call exponential overflow, no clamp");
  for(int rep=0;rep<5;++rep){fresh.assign(28,0);run(g,cls.data(),fresh.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,out.data(),score.data());for(float v:fresh)need(finite(v),"genuine source host-transfer resets remain finite");}
  printf("quality fixture: cumulative-no-transfer5calls nonfinite=%zu, sourcefresh-transfer5calls finite; not a physical accuracyPASS for cumulative overflow\n",nonfinite);
}
static void fixtures() {
  known_fixtures();Params p;size_t cases=0;
  for(int x:{2,3,8})for(int y:{2,5})for(int anchors:{1,2,4,6})for(int kind:{0,1,2,3}) {
    Geometry g={x,y,anchors,3,7,-5,12,-7,4,kind==2 ? .8f:kind==3 ? .5f:.1f,p.dir_offset};
    int n=x*y*anchors;std::vector<float> cls(n*3),seed(n*7),dirs(n*2);
    for(int i=0;i<n;++i){
      for(int c=0;c<3;++c)cls[i*3+c]=kind==0 ? 0:kind==1 ? float((i+c*3)%11-5):kind==2 ? -2.f:float((i+c)%3-1)*1000.f;
      for(int b=0;b<7;++b)seed[i*7+b]=float((i*17+b*13)%23-11)*.03f;
      dirs[2*i]=kind==0 ? 0:float(i%3);dirs[2*i+1]=kind==0 ? 0:float((i+1)%3);
    }
    compare_source(g,cls,seed,dirs,p.anchors,p.anchor_bottom_heights);++cases;
  }
  // Explicit zero, positive/negative period and adjacent-float yaw boundaries.
  Geometry g={2,2,1,3,7,0,1,0,1,.1f,p.dir_offset};std::vector<float> cls(12),seed(28),dirs(8);
  for(float angle:{0.f,p.dir_offset,std::nextafter(p.dir_offset,0.f),std::nextafter(p.dir_offset,2.f),p.dir_offset+float(M_PI),p.dir_offset-float(M_PI),-float(M_PI),float(M_PI)}) {
    for(int i=0;i<4;++i)seed[i*7+6]=angle;
    compare_source(g,cls,seed,dirs,p.anchors,p.anchor_bottom_heights);++cases;
  }
  // Extreme dimensions preserve source exp overflow/underflow, classified only.
  for(int i=0;i<4;++i){seed[i*7+3]=100.f;seed[i*7+4]=-100.f;seed[i*7+6]=1e20f;}
  compare_source(g,cls,seed,dirs,p.anchors,p.anchor_bottom_heights,false);
  std::vector<float> out(36),score(4);run(g,cls.data(),seed.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,out.data(),score.data());
  need(!finite(out[3]),"source extreme exp dimension overflow preserved");
  const unsigned infinity_bits=0x7f800000u;float infinity;memcpy(&infinity,&infinity_bits,4);
  for(int i=0;i<4;++i)seed[i*7+6]=infinity;
  compare_source(g,cls,seed,dirs,p.anchors,p.anchor_bottom_heights,false);
  run(g,cls.data(),seed.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,out.data(),score.data());
  need((bits(out[6])&0x7f800000u)==0x7f800000u && (bits(out[6])&0x007fffffu)!=0,"source infinite-angle subtraction creates NaN, not hidden by finitefix");
  printf("quality fixture: source exp overflowInf and infinite-angle NaN retained/compared, not finitephysicalPASS\n");
  printf("fixtures PASS: %zu finite shape/score/anchor/angle cases, every source inputmutation/counter/record/score bitexact; independent stable sigmoid/anchor geometry/corners/tie/threshold/angle; extreme overflow characterized separately\n",cases);
}
static std::vector<float> read(const std::string& path,size_t count) {
  std::vector<float> out(count);FILE* f=fopen(path.c_str(),"rb");need(f,"actual evidence open");
  need(fread(out.data(),4,count,f)==count && fgetc(f)==EOF,"actual evidence exact schema");need(fclose(f)==0,"actual evidence close");return out;
}
static void full(const char* directory) {
  Params p;Geometry g=geometry(p);const int n=g.x*g.y*g.anchors;
  std::string dir=std::string(directory)+"/";
  auto cls=read(dir+"classes.bin",n*3),seed=read(dir+"seed-boxes.bin",n*7),dirs=read(dir+"directions.bin",n*2);
  auto decoded=read(dir+"decoded-boxes.bin",n*7),host=read(dir+"host-boxes-after-verify.bin",n*7),records=read(dir+"records.bin",n*9),scores=read(dir+"scores.bin",n);
  std::vector<float> rng_c(n*3),rng_b(n*7),rng_d(n*2),expected(n*9),expected_scores(n);
  original_inputs(n*3,n*7,n*2,rng_c.data(),rng_b.data(),rng_d.data());
  exact(cls.data(),rng_c.data(),cls.size()*4,"every actual class RNG draw/source seed123");exact(seed.data(),rng_b.data(),seed.size()*4,"every actual box RNG draw/sourceseed123");exact(dirs.data(),rng_d.data(),dirs.size()*4,"every actual direction RNG draw/sourceseed123");
  int count=original_reference(g,rng_c.data(),rng_b.data(),rng_d.data(),p.anchors,p.anchor_bottom_heights,expected.data(),expected_scores.data());
  need(count==n,"all actual standardanchors above original threshold");
  exact(decoded.data(),rng_b.data(),decoded.size()*4,"all actual work box mutation sourcebitexact");exact(host.data(),rng_b.data(),host.size()*4,"original verify mutates hostseed ONCE after all nativecalls");
  exact(records.data(),expected.data(),records.size()*4,"all actual native9field records sourcebitexact");exact(scores.data(),expected_scores.data(),scores.size()*4,"all actual native scores sourcebitexact");
  // Full independent record model checks real saved output, not another call to production.
  for(int i=0;i<n;++i) {
    MathRecord model={};independent_record(g,i/g.anchors,i%g.anchors,cls.data(),seed.data(),dirs.data(),p.anchors,p.anchor_bottom_heights,model);
    need(model.accepted && records[i*9+8]==float(i*7),"all actual independent thresholds and recordIDs");
    int chosen=int(records[i*9+7]);need(chosen>=0 && chosen<3,"all actual classIDs inrange");
    need(model.score-model.probabilities[chosen]<1e-6,"all actual quantized class winners math");if(chosen!=model.cls)++ambiguous_classes;
    double error=std::fabs(scores[i]-model.score);max_score=std::fmax(max_score,error);need(finite(scores[i]) && error<1e-6,"all actual independent scores");
    for(int f=0;f<7;++f){error=std::fabs(records[i*9+f]-model.value[f]);max_geometry=std::fmax(max_geometry,error);need(finite(records[i*9+f]) && error<=1e-3,"all actual independent finite geometry");}
  }
  printf("FULL PASS:321408 selectedrecords/2892672fields/321408scores, every actual seed123input,2249856work andhostverifybox fields; sourceCPUbitexact and independent fullrecord math; finiteactualgeometry, source1e-6score/1e-3geometry bounds unchanged\n");
}
int main(int argc,char** argv){fixtures();if(argc==2)full(argv[1]);else need(argc==1,"accuracy [actual-evidence]");printf("independent max_geometry_abs=%.12g max_score_abs=%.12g rounded_class_ties=%zu\n",max_geometry,max_score,ambiguous_classes);}
