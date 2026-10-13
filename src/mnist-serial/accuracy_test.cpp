#define main benchmark_entry
#include "main.cpp"
#undef main
#include <algorithm>
#include <numeric>

struct Oracle {
  std::vector<double> wc,bc,ws,bs,wf,bf;
  std::vector<double> cp=std::vector<double>(3456),c=cp,sp=std::vector<double>(216),s=sp;
  std::vector<double> fp=std::vector<double>(10),f=fp;
  std::vector<double> gc=cp,gs=sp,gf=fp,dwc=std::vector<double>(150),dws=std::vector<double>(16),dwf=std::vector<double>(2160);
  std::vector<double> dbc=std::vector<double>(6),dbs=std::vector<double>(1),dbf=std::vector<double>(10);
  explicit Oracle(const Network& n) : wc(n.c1.weight.begin(),n.c1.weight.end()),bc(n.c1.bias.begin(),n.c1.bias.end()),
      ws(n.s1.weight.begin(),n.s1.weight.end()),bs(n.s1.bias.begin(),n.s1.bias.end()),
      wf(n.f.weight.begin(),n.f.weight.end()),bf(n.f.bias.begin(),n.f.bias.end()) {}
  static double sigmoid(double x) { return 1./(1.+std::exp(-x)); }
  void forward(const double image[28][28]) {
    for (int channel=0;channel<6;++channel)
      for (int y=0;y<24;++y)
        for (int x=0;x<24;++x) {
          double value=bc[channel];
          for (int ky=0;ky<5;++ky)
            for (int kx=0;kx<5;++kx)
              value += wc[channel*25+ky*5+kx]*double(float(image[y+ky][x+kx]));
          const int index=channel*576+y*24+x;
          cp[index]=value; c[index]=sigmoid(value);
        }
    for (int channel=0;channel<6;++channel)
      for (int y=0;y<6;++y)
        for (int x=0;x<6;++x) {
          double value=bs[0];
          for (int ky=0;ky<4;++ky)
            for (int kx=0;kx<4;++kx)
              value += ws[ky*4+kx]*c[channel*576+(y*4+ky)*24+x*4+kx];
          const int index=channel*36+y*6+x;
          sp[index]=value; s[index]=sigmoid(value);
        }
    for (int digit=0;digit<10;++digit) {
      double value=bf[digit];
      for (int i=0;i<216;++i) value+=wf[digit*216+i]*s[i];
      fp[digit]=value; f[digit]=sigmoid(value);
    }
  }
  void backward(const double image[28][28],unsigned int label) {
    for (int digit=0;digit<10;++digit) {
      gf[digit]=(label==unsigned(digit)?1.:0.)-f[digit]; dbf[digit]=gf[digit];
      for (int i=0;i<216;++i) dwf[digit*216+i]=gf[digit]*s[i];
    }
    for (int i=0;i<216;++i) {
      double value=0.;
      for (int digit=0;digit<10;++digit) value+=wf[digit*216+i]*gf[digit];
      gs[i]=value*s[i]*(1.-s[i]);
    }
    std::fill(dws.begin(),dws.end(),0.); std::fill(dwc.begin(),dwc.end(),0.);
    std::fill(dbc.begin(),dbc.end(),0.);
    dbs[0]=std::accumulate(gs.begin(),gs.end(),0.)/216.;
    for (int channel=0;channel<6;++channel)
      for (int y=0;y<6;++y)
        for (int x=0;x<6;++x) {
          const double delta=gs[channel*36+y*6+x];
          for (int ky=0;ky<4;++ky)
            for (int kx=0;kx<4;++kx) {
              const int index=channel*576+(y*4+ky)*24+x*4+kx;
              dws[ky*4+kx]+=delta*c[index];
              gc[index]=ws[ky*4+kx]*delta*c[index]*(1.-c[index]);
            }
        }
    for (int channel=0;channel<6;++channel)
      for (int y=0;y<24;++y)
        for (int x=0;x<24;++x) {
          const double delta=gc[channel*576+y*24+x];
          dbc[channel]+=delta/576.;
          for (int ky=0;ky<5;++ky)
            for (int kx=0;kx<5;++kx)
              dwc[channel*25+ky*5+kx]+=delta*double(float(image[y+ky][x+kx]))/576.;
        }
  }
  double loss(unsigned int label) const {
    double value=0.;
    for (int digit=0;digit<10;++digit)
      value -= label==unsigned(digit) ? std::log(f[digit]) : std::log1p(-f[digit]);
    return value;
  }
};

static double maximum_error(const std::vector<float>& actual,const std::vector<double>& expected)
{
  double maximum=0.;
  for (size_t i=0;i<actual.size();++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) return INFINITY;
    maximum=std::max(maximum,std::fabs(double(actual[i])-expected[i]));
  }
  return maximum;
}
static double derivative(Oracle& oracle,const double image[28][28],unsigned int label,
                         std::vector<double>& parameters,size_t index)
{
  const double old=parameters[index],h=1e-4;
  parameters[index]=old+h; oracle.forward(image); const double plus=oracle.loss(label);
  parameters[index]=old-h; oracle.forward(image); const double minus=oracle.loss(label);
  parameters[index]=old;
  return -(plus-minus)/(2*h); // Source accumulates the negative loss gradient.
}

int main()
{
  bool ok=true;
  // Reconstruct all constructor draws, proving actual pre-main seed-1 behavior
  // rather than mistakenly moving srand(123) ahead of weight initialization.
  std::srand(1);
  for (const Layer* layer : {&network.c1,&network.s1,&network.f})
    for (int i=0;i<layer->N;++i) {
      ok &= layer->bias[i]==.5f-float(std::rand())/float(RAND_MAX);
      for (int j=0;j<layer->M;++j)
        ok &= layer->weight[size_t(i)*layer->M+j]==.5f-float(std::rand())/float(RAND_MAX);
    }
  double image[28][28];
  for (int y=0;y<28;++y) for (int x=0;x<28;++x) image[y][x]=((y*7+x*11)%256)/255.;
  Network actual=network;
  Oracle oracle(actual);
  actual.forward(image); oracle.forward(image);
  double forward_error=0.,gradient_error=0.,update_error=0.,finite_difference_error=0.;
  for (const auto& error : {maximum_error(actual.c1.preact,oracle.cp),maximum_error(actual.c1.output,oracle.c),
                           maximum_error(actual.s1.preact,oracle.sp),maximum_error(actual.s1.output,oracle.s),
                           maximum_error(actual.f.preact,oracle.fp),maximum_error(actual.f.output,oracle.f)})
    forward_error=std::max(forward_error,error);
  const unsigned int label=3;
  oracle.backward(image,label);
  double norm=0.;for(double value:oracle.gf)norm+=value*value;
  ok &= std::fabs(actual.prepare_error(label)-std::sqrt(norm))<2e-5;
  actual.backward();
  for (double error : {maximum_error(actual.c1.d_weight,oracle.dwc),maximum_error(actual.s1.d_weight,oracle.dws),
                       maximum_error(actual.f.d_weight,oracle.dwf),maximum_error(actual.c1.d_preact,oracle.gc),
                       maximum_error(actual.s1.d_preact,oracle.gs),maximum_error(actual.f.d_preact,oracle.gf)})
    gradient_error=std::max(gradient_error,error);
  for (size_t i=0;i<oracle.wc.size();++i) oracle.wc[i]+=double(dt)*oracle.dwc[i];
  for (size_t i=0;i<oracle.ws.size();++i) oracle.ws[i]+=double(dt)*oracle.dws[i];
  for (size_t i=0;i<oracle.wf.size();++i) oracle.wf[i]+=double(dt)*oracle.dwf[i];
  for (size_t i=0;i<oracle.bc.size();++i) oracle.bc[i]+=double(dt)*oracle.dbc[i];
  for (size_t i=0;i<oracle.bs.size();++i) oracle.bs[i]+=double(dt)*oracle.dbs[i];
  for (size_t i=0;i<oracle.bf.size();++i) oracle.bf[i]+=double(dt)*oracle.dbf[i];
  for (double error : {maximum_error(actual.c1.weight,oracle.wc),maximum_error(actual.s1.weight,oracle.ws),
                       maximum_error(actual.f.weight,oracle.wf),maximum_error(actual.c1.bias,oracle.bc),
                       maximum_error(actual.s1.bias,oracle.bs),maximum_error(actual.f.bias,oracle.bf)})
    update_error=std::max(update_error,error);

  // Numerical derivatives of an independently evaluated binary cross-entropy
  // loss verify every parameter family and source's 576/216 averaging rules.
  Oracle fd(network);
  for (int index : {0,137}) {
    const double expected=actual.c1.d_weight[index]*576.;
    finite_difference_error=std::max(finite_difference_error,std::fabs(expected-derivative(fd,image,label,fd.wc,index)));
  }
  for (int index : {0,15})
    finite_difference_error=std::max(finite_difference_error,std::fabs(double(actual.s1.d_weight[index])-derivative(fd,image,label,fd.ws,index)));
  for (int index : {0,713})
    finite_difference_error=std::max(finite_difference_error,std::fabs(double(actual.f.d_weight[index])-derivative(fd,image,label,fd.wf,index)));
  for (int index : {0,3}) {
    double sum=0.;for(int i=0;i<576;++i)sum+=actual.c1.d_preact[index*576+i];
    finite_difference_error=std::max(finite_difference_error,std::fabs(sum-derivative(fd,image,label,fd.bc,index)));
    finite_difference_error=std::max(finite_difference_error,std::fabs(double(actual.f.d_preact[index])-derivative(fd,image,label,fd.bf,index)));
  }
  const double s_bias_gradient=std::accumulate(actual.s1.d_preact.begin(),actual.s1.d_preact.end(),0.);
  finite_difference_error=std::max(finite_difference_error,std::fabs(s_bias_gradient-derivative(fd,image,label,fd.bs,0)));
  ok &= forward_error<2e-5 && gradient_error<2e-5 && update_error<2e-5 && finite_difference_error<2e-4;

  // Analytical all-zero network: all activations 1/2 and classification tie 0.
  Network zero=network;
  for (Layer* layer : {&zero.c1,&zero.s1,&zero.f}) {
    std::fill(layer->weight.begin(),layer->weight.end(),0.f);
    std::fill(layer->bias.begin(),layer->bias.end(),0.f);
  }
  ok &= zero.classify(image)==0;
  for (float value:zero.f.output)ok &= value==.5f;
  zero.prepare_error(3);zero.backward();
  for (int digit=0;digit<10;++digit) {
    ok &= zero.f.bias[digit]==(digit==3?.05f:-.05f);
    for (int i=0;i<216;++i)ok &= zero.f.weight[digit*216+i]==(digit==3?.025f:-.025f);
  }
  for(float value:zero.c1.weight)ok &= value==0.f;
  for(float value:zero.s1.weight)ok &= value==0.f;
  ok &= zero.classify(image)==3;

  mnist_data* loaded=nullptr;unsigned int count=0;
  const int load=mnist_load("smoke-fixture/train-images.idx3-ubyte","smoke-fixture/train-labels.idx1-ubyte",&loaded,&count);
  ok &= load==0 && count==4;
  if(load==0)ok &= loaded[0].label==0 && loaded[0].data[0][1]==11./255.;
  std::free(loaded);
  const int truncated=mnist_load("smoke-fixture/truncated-images.idx3-ubyte","smoke-fixture/truncated-labels.idx1-ubyte",&loaded,&count);
  ok &= truncated==-5 && loaded==nullptr && count==0;
  std::printf("Independent double oracle: forward %.9g, gradients %.9g, updated parameters %.9g\n",forward_error,gradient_error,update_error);
  std::printf("Independent finite-difference loss derivatives: max error %.9g\n",finite_difference_error);
  std::printf("Initialization, all forward/backward families, analytical update and IDX tests: %s\n",ok?"PASS":"FAIL");
  return ok?0:1;
}
