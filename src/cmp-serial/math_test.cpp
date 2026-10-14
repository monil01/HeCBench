// Independent expanded-window oracle: double accumulators and a trace/window
// matrix, not the production streaming recurrence or its source CPU reference.
#define main cmp_program_main
#include "main.cpp"
#undef main
#include <iomanip>

int main(int argc, char** argv) {
  constexpr int ns=48, nc=5, first=3, fold=4;
  double worst=0;
  int checked=0;
  for (int tau: {0,1,7}) for (int scenario=0; scenario<4; ++scenario) {
    const int w=2*tau+1;
    const float dt=.004f, idt=1.f/dt;
    float c[nc]={.2f,.45f,.7f,.95f,1.2f};
    float h[first+fold]={0,0,0,.00001f,.00003f,.00006f,.0001f};
    if (scenario==1) h[first+fold-1]=1000;
    if (scenario==2) h[first+fold-2]=h[first+fold-1]=1000;
    std::vector<float> samples(fold*ns);
    for(int trace=0;trace<fold;++trace) for(int k=0;k<ns;++k)
      samples[trace*ns+k]=scenario==3 ? 0.f : float(std::sin(.19*k+.21*trace)+.1*trace);
    float num[ns*nc], stt[ns*nc];
    compute_semblances(h,c,samples.data(),num,stt,first,first+fold,idt,dt,tau,w,nc,ns);
    for(int time=0;time<ns;++time) for(int candidate=0;candidate<nc;++candidate) {
      std::vector<std::vector<double>> matrix;
      int invalid=0;
      // Travel-time rounding follows the source's FP32 definition. Everything
      // after that is an independently arranged mathematical sum in double.
      for(int trace=0;trace<fold;++trace) {
        float tzero=dt*time; tzero*=tzero;
        float travel=std::sqrt(tzero+c[candidate]*h[first+trace])*idt;
        if(!std::isfinite(travel)||travel<0||travel>=ns) {++invalid;continue;}
        const int base=int(travel);
        if(base-tau<0||base+tau+1>=ns) {++invalid;continue;}
        const double fraction=double(travel)-base;
        std::vector<double> row;
        for(int offset=-tau;offset<=tau;++offset) {
          const int k=trace*ns+base+offset;
          row.push_back((1-fraction)*samples[k]+fraction*samples[k+1]);
        }
        matrix.push_back(row);
      }
      double energy=0, linear=0, coherent=0;
      for(int window=0;window<w;++window) {
        double column=0;
        for(const auto& row:matrix) {column+=row[window];linear+=row[window];energy+=row[window]*row[window];}
        coherent+=column*column;
      }
      const bool valid=energy>1e-13&&!matrix.empty()&&invalid<2;
      const double expected=valid?coherent/(energy*matrix.size()):-1;
      const double stack=valid?linear/(w*matrix.size()):-1;
      const int idx=time*nc+candidate;
      worst=std::max(worst,std::max(std::abs(num[idx]-expected),std::abs(stt[idx]-stack)));
      if(!std::isfinite(num[idx])||!std::isfinite(stt[idx])||
         std::abs(num[idx]-expected)>1e-3||std::abs(stt[idx]-stack)>1e-3) return 1;
      ++checked;
    }
  }
  float nums[10]={.5f,.5f,.1f,-1,0,-1,0,-1,0,-1};
  float stacks[10]={2,7,9,0,0,0,0,0,0,0}, strengths[4]={}, selected[4]={};
  int indices[4]={99,99,99,99};
  redux_semblances(nums,stacks,indices,strengths,selected,5,1,2);
  if(indices[2]!=0||strengths[2]!=.5f||selected[2]!=2||indices[3]!=-1||selected[3]!=0) return 2;
  float cs[5]; h_init_c(5,cs,.25f,.5f);
  for(int k=0;k<5;++k) if(cs[k] != .5f+.25f*k) return 3;
  float scales[3]={0,2,-2}, gx[3]={8,8,8}, gy[3]={6,6,6}, zero[3]={}, half[3];
  h_init_half(3,scales,gx,gy,zero,zero,half);
  const double multipliers[3]={1,2,-.5};
  for(int k=0;k<3;++k) if(std::abs(half[k]-(100*.25*multipliers[k]*multipliers[k]/1e6))>1e-10) return 4;
  // Full original input: independently expand every candidate's window matrix
  // and verify both intermediates before the source strict-max reduction.
  if(argc==2) {
    std::string path=argv[1]; su_gather gather(path,600,5);
    const float c0=std::stof("1.98e-7")*FACTOR;
    const float c1=std::stof("1.77e-6")*FACTOR;
    const float inc=(c1-c0)*(1.f/5);
    std::vector<float> candidates(5);
    for(int k=0;k<5;++k) candidates[k]=c0+inc*k;
    const int count=gather.ns();
    const float interval=gather()[0].traces()[0].dt()/1000000.f;
    const float inverse=1.f/interval;
    const int radius=int(.002f*inverse), width=2*radius+1;
    for(int group=0;group<gather.ncdps();++group) {
      const auto& traces=gather[group].traces();
      const int fold=traces.size();
      std::vector<float> offsets(fold), input(fold*count), actual(5*count), stack(5*count);
      for(int tr=0;tr<fold;++tr) {
        const auto& trace=traces[tr];
        float scale=trace.scalco()==0?1.f:trace.scalco()<0?1.f/trace.scalco():trace.scalco();
        const float dx=(float(trace.gx())-float(trace.sx()))*scale;
        const float dy=(float(trace.gy())-float(trace.sy()))*scale;
        offsets[tr]=.25f*(dx*dx+dy*dy)/FACTOR;
        std::copy(trace.data().begin(),trace.data().end(),input.begin()+tr*count);
      }
      compute_semblances(offsets.data(),candidates.data(),input.data(),actual.data(),stack.data(),0,fold,inverse,interval,radius,width,5,count);
      for(int sample=0;sample<count;++sample) for(int candidate=0;candidate<5;++candidate) {
        std::vector<double> sums(width,0);
        double energy=0, linear=0;
        int accepted=0, invalid=0;
        for(int tr=0;tr<fold;++tr) {
          float zero=interval*sample; zero*=zero;
          const float travel=std::sqrt(zero+candidates[candidate]*offsets[tr])*inverse;
          if(!std::isfinite(travel)||travel<0||travel>=count) {++invalid;continue;}
          const int base=int(travel);
          if(base-radius<0||base+radius+1>=count) {++invalid;continue;}
          ++accepted;
          const double fraction=double(travel)-base;
          for(int window=0;window<width;++window) {
            const int k=tr*count+base-radius+window;
            const double value=(1-fraction)*input[k]+fraction*input[k+1];
            sums[window]+=value; energy+=value*value; linear+=value;
          }
        }
        double coherent=0; for(double sum:sums) coherent+=sum*sum;
        const bool valid=energy>1e-13&&accepted&&invalid<2;
        const double expected=valid?coherent/(energy*accepted):-1;
        const double expected_stack=valid?linear/(width*accepted):-1;
        const int k=sample*5+candidate;
        const double error=std::max(std::abs(expected-actual[k]),std::abs(expected_stack-stack[k]));
        worst=std::max(worst,error);
        if(!std::isfinite(actual[k])||!std::isfinite(stack[k])||error>1e-3) {
          std::cerr<<"Oracle mismatch group="<<group<<" sample="<<sample<<" candidate="<<candidate<<" error="<<error<<'\n';return 5;
        }
        ++checked;
      }
    }
  }
  std::cout<<"PASS independent window-matrix oracle: "<<checked<<" candidate rows; max_abs="
           <<std::setprecision(12)<<worst<<"; reduction ties/sentinel/global offsets/scalco/grid covered\n";
}
