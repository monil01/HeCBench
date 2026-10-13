#include <chrono>
#include <cstring>
#include <vector>
#include "fem.h"

void MaxwellsRun3d(Mesh *mesh, double FinalTime, double dt, bool check) {
  double time=0;
  int tstep=0;
  const int size=mesh->K*p_Np*p_Nfields;
  std::vector<float> oldQ, oldRes;
  if(check) { oldQ.resize(size); oldRes.resize(size); }
  const auto start=std::chrono::steady_clock::now();
  /* Preserve the source's override, including its final-step clipping. */
  dt=0.001;
  while(time<FinalTime) {
    if(time+dt>FinalTime) dt=FinalTime-time;
    for(int stage=0;stage<5;++stage) {
      float a=(float)mesh->rk4a[stage], b=(float)mesh->rk4b[stage], h=(float)dt;
      if(check) {
        memcpy(oldQ.data(),mesh->f_Q,size*sizeof(float));
        memcpy(oldRes.data(),mesh->f_resQ,size*sizeof(float));
      }
      MaxwellsRHS3d(mesh,a,b,h);
      if(check) CheckStage(mesh,oldQ.data(),oldRes.data(),a,b,h);
    }
    time+=dt; ++tstep;
  }
  double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  double flopsV=p_Np*p_Np*36+p_Np*66;
  double flopsS=p_Nfp*p_Nfaces*(15+10+36)+p_Np*(p_Nfaces*p_Nfp*12+6);
  double flopsR=p_Np*p_Nfields*4;
  printf("procid=%d N=%d time=%lg GFLOPS/s=%lg\n",mesh->procid,p_N,elapsed,
         5*tstep*(flopsV+flopsS+flopsR)*mesh->K/(1.e9*elapsed));
}

int main(int argc,char **argv) {
  if(argc<2 || argc>3 || (argc==3 && strcmp(argv[2],"--check")!=0)) {
    fprintf(stderr,"Usage: %s mesh.neu [--check]\n",argv[0]); return 1;
  }
  bool check=argc==3;
  Mesh *mesh=ReadMesh3d(argv[1]);
  FacePair3d(mesh);
  StartUp3d(mesh);
  const int size=mesh->K*p_Np;
  std::vector<double> Hx(size,0),Hy(size,0),Hz(size,0),Ex(size,0),Ey(size,0),Ez(size);
  for(int k=0;k<mesh->K;++k) for(int n=0;n<p_Np;++n)
    Ez[k*p_Np+n]=cos(M_PI*mesh->x[k][n])*cos(M_PI*mesh->y[k][n])*cos(M_PI*mesh->z[k][n]);
  double dt=InitCPU3d(mesh,p_Nfields);
  cpu_set_data3d(mesh,Hx.data(),Hy.data(),Hz.data(),Ex.data(),Ey.data(),Ez.data());
  dt=.5*dt/((p_N+1)*(p_N+1));
  printf("dt = %f\n",dt);
  if(check) CheckOperators(mesh);
  const double FinalTime=.00050;
  MaxwellsRun3d(mesh,FinalTime,dt,check);
  cpu_get_data3d(mesh,Hx.data(),Hy.data(),Hz.data(),Ex.data(),Ey.data(),Ez.data());
  double minEz=Ez[0],maxEz=Ez[0];
  for(int n=0;n<size;++n) {
    minEz=(minEz>Ez[n])?Ez[n]:minEz;
    maxEz=(maxEz<Ez[n])?Ez[n]:maxEz;
    if(!std::isfinite(Ez[n])) { fprintf(stderr,"FAIL: nonfinite Ez\n"); DestroyMesh(mesh); return 1; }
    printf("%e\n",Ez[n]);
  }
  printf("t=%f Ez in [ %f, %f ] \n",FinalTime,minEz,maxEz);
  DestroyMesh(mesh);
  return 0;
}
