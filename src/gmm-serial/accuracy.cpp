// Independent diagnostics only. Production never calls these mathematical oracles.
#define main gmm_driver_main
#include "main.cpp"
#undef main
#include <algorithm>
#include <cmath>

static size_t checks=0;
static long double worst=0;
static void require(bool ok,const char* label) {
  ++checks;
  if (!ok) { fprintf(stderr,"ACCURACY FAIL %s check=%zu\n",label,checks); exit(1); }
}
static void close_to(long double actual,long double expected,const char* label,long double tol=1e-3L) {
  long double scaled=fabsl(actual-expected)/std::max(1.L,fabsl(expected));
  worst=std::max(worst,scaled);
  require(std::isfinite(actual) && std::isfinite(expected) && scaled<=tol,label);
}

// Gauss-Jordan with row pivoting, unlike production's in-place LU inverse.
static long double inverse_math(const float* input,int D,std::vector<long double>& inv) {
  std::vector<long double> a(size_t(D)*D);
  inv.assign(size_t(D)*D,0.L);
  for (int i=0;i<D*D;++i) a[i]=input[i];
  for (int i=0;i<D;++i) inv[i*D+i]=1.L;
  long double det=1.L;
  for (int k=0;k<D;++k) {
    int p=k;
    for (int r=k+1;r<D;++r) if (fabsl(a[r*D+k])>fabsl(a[p*D+k])) p=r;
    if (p!=k) {
      for (int j=0;j<D;++j) { std::swap(a[k*D+j],a[p*D+j]); std::swap(inv[k*D+j],inv[p*D+j]); }
      det=-det;
    }
    long double pivot=a[k*D+k];
    require(pivot!=0.L,"independent inverse pivot");
    det*=pivot;
    for (int j=0;j<D;++j) { a[k*D+j]/=pivot; inv[k*D+j]/=pivot; }
    for (int r=0;r<D;++r) if (r!=k) {
      long double scale=a[r*D+k];
      for (int j=0;j<D;++j) { a[r*D+j]-=scale*a[k*D+j]; inv[r*D+j]-=scale*inv[k*D+j]; }
    }
  }
  return logl(fabsl(det));
}

static void fixture(int D,int K,int N) {
  std::vector<float> data(size_t(D)*N), event(size_t(D)*N);
  for (int d=0;d<D;++d) for (int e=0;e<N;++e) {
    float x=0.7f*sinf((e+1)*(d+1)*0.31f)+0.3f*cosf((e+3)*(d+2)*0.17f);
    data[d*N+e]=event[e*D+d]=x;
  }
  clusters_t s,ref;
  setupCluster(&s,K,N,D); setupCluster(&ref,K,N,D);
  seed_source(event.data(),s,D,K,N);
  seed_clusters_cpu(event.data(),&ref,D,K,N);
  for (int c=0;c<K;++c) {
    close_to(s.avgvar[c],ref.avgvar[c],"source seed avgvar",0.L);
    close_to(s.N[c],(long double)N/K,"seed count");
    close_to(s.pi[c],1.L/K,"seed probability");
    float spacing=K>1 ? (N-1.f)/(K-1.f) : 0.f;
    for (int d=0;d<D;++d) close_to(s.means[c*D+d],event[(int)(c*spacing)*D+d],"seed all lanes",0.L);
    // Well-conditioned full covariance, including off-diagonal entries.
    for (int i=0;i<D;++i) for (int j=0;j<D;++j) {
      close_to(s.R[c*D*D+i*D+j],i==j ? 1.L : 0.L,"seed all covariance lanes",0.L);
      s.R[c*D*D+i*D+j]=(i==j ? 1.2f+0.01f*i+0.02f*c : 0.03f/(1+abs(i-j)));
    }
    s.N[c]=c==K-1 && K>1 ? 0.25f : 2.f+c;
    s.avgvar[c]=0.125f;
  }
  constants_source(s,D,K);
  long double sumN=0.L;
  for (int c=0;c<K;++c) sumN+=s.N[c];
  for (int c=0;c<K;++c) {
    std::vector<long double> inv;
    long double logdet=inverse_math(s.R+c*D*D,D,inv);
    close_to(s.constant[c],-D*0.5L*logl(2.L*acosl(-1.L))-0.5L*logdet,"Gaussian normalizer");
    close_to(s.pi[c],s.N[c]<.5f ? 1e-10L : s.N[c]/sumN,"count/pi threshold");
    for (int i=0;i<D*D;++i) close_to(s.Rinv[c*D*D+i],inv[i],"independent inverse");
    for (int i=0;i<D;++i) for (int j=0;j<D;++j) {
      long double residual=0.L;
      for (int k=0;k<D;++k) residual+=(long double)s.R[c*D*D+i*D+k]*s.Rinv[c*D*D+k*D+j];
      close_to(residual,i==j ? 1.L:0.L,"inverse identity residual",1e-5L);
    }
  }
  std::vector<long double> expected(size_t(K)*N);
  long double like=0.L;
  for (int e=0;e<N;++e) {
    long double denom=0.L;
    for (int c=0;c<K;++c) {
      std::vector<long double> inv;
      long double logdet=inverse_math(s.R+c*D*D,D,inv),q=0.L;
      for (int i=0;i<D;++i) for (int j=0;j<D;++j)
        q+=((long double)data[i*N+e]-s.means[c*D+i])*((long double)data[j*N+e]-s.means[c*D+j])*inv[i*D+j];
      expected[c*N+e]=expl(-.5L*q-.5L*D*logl(2.L*acosl(-1.L))-.5L*logdet)*(long double)s.pi[c];
      denom+=expected[c*N+e];
    }
    like+=logl(denom);
    for (int c=0;c<K;++c) expected[c*N+e]/=denom;
  }
  // Independent source CPU E-step receives identical starting arrays.
  copy_active_clusters(&ref,&s,K,D,N);
  float source_like=estep_cpu(data.data(),&ref,D,K,N);
  float actual_like=estep_source(data.data(),s,D,K,N);
  close_to(actual_like,like,"independent total likelihood");
  close_to(actual_like,source_like,"source CPU total likelihood");
  for (int i=0;i<K*N;++i) {
    close_to(s.memberships[i],expected[i],"independent every responsibility");
    close_to(s.memberships[i],ref.memberships[i],"source every responsibility");
  }
  // Explicit known empty-cluster branch as well as positive-weight covariance.
  if (K>1) for (int e=0;e<N;++e) s.memberships[(K-1)*N+e]=0.f;
  copy_active_clusters(&ref,&s,K,D,N);
  mstep_cpu(data.data(),&ref,D,K,N);
  std::vector<long double> count(K),means(size_t(K)*D),cov(size_t(K)*D*D);
  for (int c=0;c<K;++c) {
    for (int e=0;e<N;++e) count[c]+=s.memberships[c*N+e];
    for (int d=0;d<D;++d) {
      long double sum=0.L;
      for (int e=0;e<N;++e) sum+=(long double)s.memberships[c*N+e]*data[d*N+e];
      means[c*D+d]=count[c]>.5L ? sum/count[c] : 0.L;
    }
    for (int i=0;i<D;++i) for (int j=0;j<D;++j) {
      long double sum=i==j ? s.avgvar[c] : 0.L;
      for (int e=0;e<N;++e)
        sum+=((long double)data[i*N+e]-means[c*D+i])*((long double)data[j*N+e]-means[c*D+j])*s.memberships[c*N+e];
      cov[c*D*D+i*D+j]=count[c]>.5L ? sum/count[c] : (i==j ? 1.L:0.L);
    }
  }
  mstep_source(data.data(),s,D,K,N);
  for (int c=0;c<K;++c) {
    close_to(s.N[c],count[c],"independent count");
    close_to(s.N[c],ref.N[c],"source count");
    for (int d=0;d<D;++d) {
      close_to(s.means[c*D+d],means[c*D+d],"independent weighted mean");
      close_to(s.means[c*D+d],ref.means[c*D+d],"source weighted mean");
    }
    for (int i=0;i<D*D;++i) {
      close_to(s.R[c*D*D+i],cov[c*D*D+i],"independent covariance/regularizer/empty");
      close_to(s.R[c*D*D+i],ref.R[c*D*D+i],"source covariance");
    }
  }
  freeCluster(&s); freeCluster(&ref);
  printf("stage fixture D=%d K=%d N=%d PASS\n",D,K,N);
}

static void merge_known() {
  clusters_t s,out;
  setupCluster(&s,2,1,2);setupCluster(&out,1,1,2);
  s.N[0]=2.f;s.N[1]=6.f;s.pi[0]=.25f;s.pi[1]=.75f;s.avgvar[0]=.125f;
  float mu[4]={-2.f,1.f,2.f,3.f};memcpy(s.means,mu,sizeof(mu));
  float matrices[8]={2.f,.5f,.5f,1.f,1.f,-.25f,-.25f,3.f};memcpy(s.R,matrices,sizeof(matrices));
  s.constant[0]=-2.f;s.constant[1]=-3.f;
  add_clusters(s,0,1,out,2);
  close_to(out.N[0],8.L,"merged count",0.L);
  close_to(out.pi[0],1.L,"merged probability",0.L);
  close_to(out.means[0],1.L,"merged mean x",0.L);
  close_to(out.means[1],2.5L,"merged mean y",0.L);
  // E[xx^T]-E[x]E[x]^T, separate from production's centered mixture formula.
  long double means[2]={1.L,2.5L};
  for (int i=0;i<2;++i) for (int j=0;j<2;++j) {
    long double moment=.25L*((long double)matrices[i*2+j]+(long double)mu[i]*mu[j])+
                            .75L*((long double)matrices[4+i*2+j]+(long double)mu[2+i]*mu[2+j]);
    close_to(out.R[i*2+j],moment-means[i]*means[j],"merged raw second moment",0.L);
  }
  std::vector<long double> inv;
  long double ln_det=inverse_math(out.R,2,inv);
  close_to(out.constant[0],-logl(2.L*acosl(-1.L))-.5L*ln_det/logl(10.L),"source host merge log10 (intentional)");
  for (int i=0;i<4;++i) close_to(out.Rinv[i],inv[i],"merged inverse");
  long double distance=-22.L-8.L*out.constant[0];
  close_to(cluster_distance(s,0,1,out,2),distance,"exhaustive merge distance expression");
  copy_cluster(s,1,out,0,2);
  close_to(s.N[1],8.L,"cluster compaction",0.L);
  close_to(s.means[2],1.L,"cluster compaction means",0.L);
  freeCluster(&out);freeCluster(&s);
}

static void pipeline_known(int target) {
  const int N=128,D=2;
  std::vector<float> data(N*D);
  for (int e=0;e<N;++e) {
    data[e*D]=(e<64 ? -2.f : 2.f)+.2f*(e%8-3);
    data[e*D+1]=.3f*((e/8)%8-3)+.1f*(e%3);
  }
  int final;
  clusters_t* out=cluster(4,target,&final,D,N,data.data());
  require(final==target,"full desired-order traversal");
  require(verifyWithCpuReference(out,final,4,target,D,N,data.data()),"full source CPU pipeline");
  for (int e=0;e<N;++e) {
    long double sum=0;
    for (int c=0;c<final;++c) sum+=out->memberships[c*N+e];
    close_to(sum,1.L,"full pipeline posterior normalization");
  }
  if (target==1) {
    long double mu[2]={0,0};
    for (int e=0;e<N;++e) for (int d=0;d<D;++d) mu[d]+=(long double)data[e*D+d]/N;
    for (int d=0;d<D;++d) close_to(out->means[d],mu[d],"single Gaussian known mean");
    for (int i=0;i<D;++i) for (int j=0;j<D;++j) {
      long double sum=i==j ? out->avgvar[0] : 0.L;
      for (int e=0;e<N;++e) sum+=((long double)data[e*D+i]-mu[i])*((long double)data[e*D+j]-mu[j]);
      close_to(out->R[i*D+j],sum/N,"single Gaussian known covariance");
    }
  }
  freeCluster(out);free(out);
}

int main() {
  float lanes[256]={16777216.f,1.f,-16777216.f,1.f};
  require(xor_sum(lanes,256)==2.f,"literal XOR FP32 order (sequential would be1)");
  float known[4]={2.f,1.f,1.f,2.f}, logdet;
  invert(known,2,&logdet);
  close_to(known[0],2.L/3,"known inverse"); close_to(known[1],-1.L/3,"known inverse offdiag");
  close_to(logdet,logl(3.L),"natural determinant");
  float singular[4]={1.f,1.f,1.f,1.f};
  invert(singular,2,&logdet);
  require(!isfinite(singular[0]) || !isfinite(logdet),"source singular behavior not silently regularized");
  float diagonal[24*24]={0};
  long double diagonal_log=0;
  for (int i=0;i<24;++i) { diagonal[i*24+i]=(float)(i+1);diagonal_log+=logl(i+1.L); }
  invert(diagonal,24,&logdet);
  for (int i=0;i<24;++i) for (int j=0;j<24;++j)
    close_to(diagonal[i*24+j],i==j?1.L/(i+1):0.L,"known diagonal inverse");
  close_to(logdet,diagonal_log,"known diagonal determinant");
  clusters_t threshold;
  setupCluster(&threshold,1,1,1);
  threshold.memberships[0]=.5f; threshold.avgvar[0]=.125f;
  float point=2.f;
  mstep_source(&point,threshold,1,1,1);
  close_to(threshold.N[0],.5L,"exact half count",0.L);
  close_to(threshold.means[0],0.L,"half count inactive mean",0.L);
  close_to(threshold.R[0],1.L,"half count identity covariance",0.L);
  constants_source(threshold,1,1);
  close_to(threshold.pi[0],1.L,"half count active pi",0.L);
  freeCluster(&threshold);
  for (int D: {1,2,3,24}) for (int N: {1,17,257,1009}) fixture(D,7,N);
  fixture(2,1,33); fixture(3,2,513);
  merge_known();pipeline_known(1);pipeline_known(2);
  // Deliberate source verifier adversaries: no NaN or hidden smaller absolute
  // error with worse relative error may pass the all-element finite gate.
  std::vector<int> mapping(1,0);
  float bad[2]={NAN,0.f}, good[2]={0.f,0.f};
  require(!compareMappedClusterArray("intentional NaN",bad,good,mapping,1,2,.05f,.05f),"NaN rejection");
  bad[0]=9900.f;bad[1]=1.f;good[0]=10000.f;good[1]=0.f;
  require(!compareMappedClusterArray("intentional mismatch",bad,good,mapping,1,2,.05f,.05f),"mismatch rejection");
  printf("ACCURACY PASS checks=%zu worst_scaled=%.10Lg\n",checks,worst);
}
