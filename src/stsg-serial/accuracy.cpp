#include "Filter.h"
#include "Raster.h"
#include <cmath>
#include <iostream>
#include <numeric>

using std::vector;
using Real = long double;
static size_t checks=0;
static Real max_error=0;
static void check(Real actual,Real expected,const char* stage) {
  Real error=std::abs(actual-expected);
  if(!std::isfinite(actual) || !std::isfinite(expected) || error>1e-3L*std::max(1.L,std::abs(expected)))
    throw std::runtime_error(std::string(stage)+" mismatch: "+std::to_string(double(actual))+" expected "+std::to_string(double(expected)));
  ++checks; max_error=std::max(max_error,error);
}

// Independent dense elimination, used to derive SG kernels from polynomial
// least squares and natural-spline second derivatives (not copied constants).
static vector<Real> solve(vector<vector<Real>> a,vector<Real> b) {
  int n=b.size();
  for(int k=0;k<n;++k) {
    int pivot=k; for(int i=k+1;i<n;++i)if(std::abs(a[i][k])>std::abs(a[pivot][k]))pivot=i;
    std::swap(a[k],a[pivot]);std::swap(b[k],b[pivot]);
    if(std::abs(a[k][k])<1e-25L)throw std::runtime_error("Singular oracle system");
    Real p=a[k][k];for(int j=k;j<n;++j)a[k][j]/=p;b[k]/=p;
    for(int i=0;i<n;++i)if(i!=k){Real f=a[i][k];for(int j=k;j<n;++j)a[i][j]-=f*a[k][j];b[i]-=f*b[k];}
  }
  return b;
}
static vector<Real> sg_weights(int degree) {
  vector<vector<Real>> gram(degree+1,vector<Real>(degree+1));
  for(int i=0;i<=degree;++i)for(int j=0;j<=degree;++j)
    for(int x=-4;x<=4;++x)gram[i][j]+=std::pow(Real(x),i+j);
  vector<Real> unit(degree+1);unit[0]=1;
  vector<Real> polynomial=solve(gram,unit),w(9);
  for(int x=-4;x<=4;++x)for(int j=0;j<=degree;++j)w[x+4]+=polynomial[j]*std::pow(Real(x),j);
  return w;
}
static vector<Real> smooth(const vector<Real>& v,int degree) {
  auto w=sg_weights(degree);vector<Real> result(v.size());
  for(int k=0;k<int(v.size());++k)for(int x=-4;x<=4;++x)
    result[k]+=w[x+4]*v[std::max(0,std::min(int(v.size())-1,k+x))];
  return result;
}
static void linear_fill(vector<Real>& v,const vector<int>& valid) {
  if(valid.size()<2)return;
  for(int k=0;k<int(v.size());++k) {
    if(std::find(valid.begin(),valid.end(),k)!=valid.end())continue;
    auto it=std::upper_bound(valid.begin(),valid.end(),k);
    int b=it==valid.begin()?1:it==valid.end()?valid.size()-1:it-valid.begin();
    int x0=valid[b-1],x1=valid[b];
    v[k]=v[x0]+(v[x1]-v[x0])*Real(k-x0)/(x1-x0);
  }
}
static Real natural_spline(const vector<Real>& v,const vector<int>& valid,int k) {
  auto it=std::upper_bound(valid.begin(),valid.end(),k);
  int lo=it-valid.begin()-1;
  int begin=std::max(0,std::min(int(valid.size())-4,lo-1));
  vector<vector<Real>> matrix(4,vector<Real>(4));vector<Real> rhs(4);
  matrix[0][0]=matrix[3][3]=1;
  for(int q=1;q<3;++q) {
    int a=valid[begin+q-1],b=valid[begin+q],c=valid[begin+q+1];
    matrix[q][q-1]=b-a;matrix[q][q]=2*(c-a);matrix[q][q+1]=c-b;
    rhs[q]=6*((v[c]-v[b])/(c-b)-(v[b]-v[a])/(b-a));
  }
  auto m=solve(matrix,rhs);
  int q=std::max(0,std::min(2,lo-begin));
  int a=valid[begin+q],b=valid[begin+q+1];Real h=b-a,A=(b-k)/h,B=(k-a)/h;
  return A*v[a]+B*v[b]+((A*A*A-A)*m[q]+(B*B*B-B)*m[q+1])*h*h/6;
}
static Real distance(const vector<Real>& a,const vector<Real>& b,const vector<Real>& w) {
  Real d=0;for(size_t k=0;k<a.size();++k)d+=w[k]*std::abs(a[k]-b[k]);return d;
}
static vector<Real> iterate(const vector<Real>& input,vector<Real> curve,const vector<Real>& w,int limit) {
  Real d=distance(input,curve,w),best=d;vector<Real> saved=curve;
  for(int iteration=1;iteration<limit && d<=best;++iteration) {
    saved=curve;vector<Real> envelope(input.size());
    for(size_t k=0;k<input.size();++k)envelope[k]=std::max(input[k],curve[k]);
    curve=smooth(envelope,6);best=d;d=distance(input,curve,w);
  }
  return saved;
}

static void conversion_and_reference() {
  constexpr int X=5,H=2,B=23,Y=3,P=X*H;
  vector<short> raw(P*B*Y);vector<unsigned char> qa(raw.size());
  vector<float> v(raw.size()),q(raw.size());
  const short values[]={-2001,-2000,0,1500,10000,10001,32767,-32768};
  for(size_t k=0;k<raw.size();++k){raw[k]=values[k%8];qa[k]=k%6;}
  for(int j=0;j<H;++j)for(int i=0;i<X;++i)Short_to_Float(raw.data(),qa.data(),X,H,B,Y,v.data(),q.data(),i,j);
  for(size_t k=0;k<v.size();++k){Real expected=Real(raw[k])/10000;check(v[k],expected,"conversion");check(q[k],expected<-.2L||expected>1||qa[k]>3?-1:qa[k],"quality");}
  for(int dissimilar=0;dissimilar<2;++dissimilar) {
    for(int y=0;y<Y;++y)for(int b=0;b<B;++b)for(int p=0;p<P;++p) {
      int idx=p+b*P+y*P*B;
      v[idx]=(0.20f+0.018f*b+0.003f*p)*(1+0.1f*y);
      q[idx]=(b==0||b==5||b==B-1||(dissimilar&&y==2))?3:y%2;
    }
    int stride=std::max((Y+1)*Y,Y+2+Y*B);
    vector<float> reference(P*B),scratch(P*stride);vector<int> indices(P*B);
    for(int j=0;j<H;++j)for(int i=0;i<X;++i)
      Generate_NDVI_reference(.9f,2,v.data(),q.data(),X,H,B,Y,reference.data(),scratch.data(),indices.data(),i,j);
    for(int p=0;p<P;++p) {
      vector<Real> expected(B);vector<int> valid;
      for(int b=1;b<B-1;++b)if(b!=5) {
        valid.push_back(b);for(int y=0;y<(dissimilar?2:Y);++y)expected[b]+=v[p+b*P+y*P*B];
        expected[b]/=dissimilar?2:Y;
      }
      linear_fill(expected,valid);
      for(int b=0;b<B;++b)check(reference[p+b*P],expected[b],"year selection/interpolation");
    }
  }
}
static Real covariance(const vector<Real>& a,const vector<Real>& b) {
  Real ma=std::accumulate(a.begin(),a.end(),0.L)/a.size(),mb=std::accumulate(b.begin(),b.end(),0.L)/b.size(),c=0;
  for(size_t k=0;k<a.size();++k)c+=(a[k]-ma)*(b[k]-mb);
  return c;
}
static void regression() {
  constexpr int X=3,H=3,B=23,Y=4,P=X*H,W=1,A=9,S=2*B+8;
  vector<float> v(P*B*Y),q(v.size()),r(P*B),res(P*4*S);
  for(int p=0;p<P;++p)for(int b=0;b<B;++b) {
    r[p+b*P]=.3f+.01f*b+.005f*p*std::sin(float(b));
    for(int y=0;y<Y;++y){int idx=p+b*P+y*P*B;v[idx]=r[p+b*P]*(.85f+.06f*y+.03f*std::sin(float(b+p+y)));q[idx]=(b+p+y)%11==0?3:1;}
  }
  for(int j=0;j<H;++j)for(int i=0;i<X;++i)Compute_d_res(v.data(),q.data(),r.data(),0,H,0,0,X,H,B,Y,W,res.data(),i,j);
  for(int p=0;p<P;++p)for(int other=0;other<P;++other) {
    int dx=other%X-p%X,dy=other/X-p/X;if(std::abs(dx)>W||std::abs(dy)>W)continue;
    vector<Real> xref,yref,x,y;
    for(int b=0;b<B;++b) {
      xref.push_back(r[other+b*P]);yref.push_back(r[p+b*P]);
      for(int yr=0;yr<Y;++yr)if(q[other+b*P+yr*P*B]<=1&&q[p+b*P+yr*P*B]<=1){
        // The source rounds normalized ratios to float before accumulating.
        x.push_back(float(v[other+b*P+yr*P*B]/r[other+b*P]));
        y.push_back(float(v[p+b*P+yr*P*B]/r[p+b*P]));
      }
    }
    int idx=p*4*S+(dx+W)+(dy+W)*(2*W+1);
    check(res[idx],covariance(xref,yref)/std::sqrt(covariance(xref,xref)*covariance(yref,yref)),"reference Pearson");
    if(x.size()>=30) {
      Real slope=covariance(x,y)/covariance(x,x);
      Real intercept=std::accumulate(y.begin(),y.end(),0.L)/y.size()-slope*std::accumulate(x.begin(),x.end(),0.L)/x.size();
      check(res[idx+S],slope,"OLS slope");check(res[idx+2*S],intercept,"OLS intercept");
      check(res[idx+3*S],covariance(x,y)/std::sqrt(covariance(x,x)*covariance(y,y)),"ratio Pearson");
    }
  }
  (void)A;
}
static void filtering(bool spatial,bool snow) {
  constexpr int X=3,H=3,P=X*H,B=23,Y=3,W=1,A=9,S=2*B+8,I=2*A+2*B;
  const int center=4;
  vector<float> v(P*B*Y),q(v.size(),1),ref(P*B,1),out(v.size()),input(P*B),res(P*4*S),scratch(P*3*A);
  vector<int> indices(P*I);
  for(int yr=0;yr<Y;++yr)for(int b=0;b<B;++b)for(int p=0;p<P;++p) {
    Real base=.32L+.011L*b+.025L*std::sin(.35L*b)+.004L*yr;
    v[p+b*P+yr*P*B]=base+(p==center?.035L*std::sin(.9L*b+.2L*yr):0);
    if(spatial&&p!=center&&b==7)q[p+b*P+yr*P*B]=3;
    if(p==center&&(b==0||b==9||b==B-1))q[p+b*P+yr*P*B]=3;
    if(p==center&&b==4)q[p+b*P+yr*P*B]=0;
    if(p==center&&b==2)q[p+b*P+yr*P*B]=2;
  }
  if(spatial)for(int k=0;k<A;++k){res[center*4*S+k]=k==4?1.f:.95f;res[center*4*S+S+k]=1;res[center*4*S+3*S+k]=1;}
  vector<vector<Real>> original(Y,vector<Real>(B));
  for(int yr=0;yr<Y;++yr)for(int b=0;b<B;++b)original[yr][b]=v[center+b*P+yr*P*B];
  STSG_filter(v.data(),q.data(),ref.data(),0,H,0,0,X,H,B,Y,W,.9f,snow,out.data(),input.data(),res.data(),scratch.data(),indices.data(),1,1);
  for(int yr=0;yr<Y;++yr) {
    vector<Real> obs=original[yr],trend(B),weights(B);vector<int> valid;
    Real baseline=0;int nbase=0;
    if(snow)for(int y=0;y<Y;++y)for(int b=0;b<6;++b)if(q[center+b*P+y*P*B]<=1){baseline+=original[y][b];++nbase;}
    if(spatial) {
      for(int b=0;b<B;++b)if(b!=7){trend[b]=v[b*P+yr*P*B];valid.push_back(b);}
      trend[7]=natural_spline(trend,valid,7);
      if(snow){obs[2]=trend[2]=baseline/nbase;}
      Real mean=0;int count=0;
      for(int b=0;b<B;++b)if(q[center+b*P+yr*P*B]<=1){weights[b]=obs[b]-trend[b];mean+=weights[b];++count;}else weights[b]=-1;
      for(auto& w:weights)if(w==-1)w=mean/count;
      // Preserve the source's sequential in-place weight normalization.
      for(int b=0;b<B;++b){Real low=std::min(0.L,*std::min_element(weights.begin(),weights.end())),high=std::max(0.L,*std::max_element(weights.begin(),weights.end()));weights[b]=(weights[b]-low)/(high-low);}
      for(int b=0;b<B;++b){float quality=q[center+b*P+yr*P*B];if(quality==0)trend[b]=obs[b];if(quality!=0&&quality!=1)obs[b]=trend[b];}
      auto result=iterate(obs,trend,weights,50);
      auto saved=result;
      for(int b=0;b<B-4;++b)if(saved[b]>saved[b+1]&&saved[b+1]<saved[b+2]&&saved[b+2]>saved[b+3]&&saved[b+3]<saved[b+4]){result[b+1]=(saved[b]+saved[b+2])/2;result[b+3]=(saved[b+2]+saved[b+4])/2;}
      for(int b=0;b<B;++b)check(out[center+b*P+yr*P*B],result[b],"spatial/spline/weighted SG");
    } else {
      if(snow)obs[2]=baseline/nbase;
      for(int b=0;b<B;++b)if(q[center+b*P+yr*P*B]<=2)valid.push_back(b);
      linear_fill(obs,valid);trend=smooth(obs,2);
      Real maximum=0;for(int b=0;b<B;++b)maximum=std::max(maximum,std::abs(obs[b]-trend[b]));
      for(int b=0;b<B;++b)weights[b]=obs[b]>=trend[b]?1:1-(trend[b]-obs[b])/maximum;
      auto result=iterate(obs,trend,weights,15);
      for(int b=0;b<B;++b)check(out[center+b*P+yr*P*B],result[b],"fallback/snow/weighted SG");
    }
  }
}
int main() {
  try {
    conversion_and_reference();regression();
    filtering(false,false);filtering(false,true);filtering(true,false);filtering(true,true);
    std::cout<<"Independent accuracy PASS: "<<checks<<" comparisons, max absolute error "<<double(max_error)<<", tolerance 1e-3*max(1,abs(expected))\n";
    return 0;
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
