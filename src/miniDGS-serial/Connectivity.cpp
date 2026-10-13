#include "fem.h"

/* All elements stay in input order; sorted vertex triples replace MPI face pairing. */
struct Face { int v[3], k, f; };
static int compare(const void *aa,const void *bb) {
  const Face *a=(const Face*)aa, *b=(const Face*)bb;
  for(int j=2;j>=0;--j) if(a->v[j]!=b->v[j]) return a->v[j]<b->v[j]?-1:1;
  return 0;
}
void FacePair3d(Mesh *mesh) {
  const int vertices[4][3]={{0,1,2},{0,1,3},{1,2,3},{0,2,3}};
  Face *faces=(Face*)calloc(mesh->K*4,sizeof(Face));
  mesh->EToE=BuildIntMatrix(mesh->K,4);
  mesh->EToF=BuildIntMatrix(mesh->K,4);
  mesh->EToP=BuildIntMatrix(mesh->K,4);
  for(int k=0;k<mesh->K;++k) for(int f=0;f<4;++f) {
    Face &a=faces[4*k+f]; a.k=k; a.f=f;
    for(int j=0;j<3;++j) a.v[j]=mesh->EToV[k][vertices[f][j]];
    for(int j=0;j<3;++j) for(int l=j+1;l<3;++l)
      if(a.v[j]>a.v[l]) { int tmp=a.v[j]; a.v[j]=a.v[l]; a.v[l]=tmp; }
    mesh->EToE[k][f]=k; mesh->EToF[k][f]=f;
  }
  qsort(faces,mesh->K*4,sizeof(Face),compare);
  for(int i=0;i<mesh->K*4;) {
    int end=i+1;
    while(end<mesh->K*4 && compare(faces+i,faces+end)==0) ++end;
    if(end-i>2) { fprintf(stderr,"Nonmanifold mesh\n"); exit(1); }
    if(end-i==2) {
      const Face &a=faces[i], &b=faces[i+1];
      mesh->EToE[a.k][a.f]=b.k; mesh->EToF[a.k][a.f]=b.f;
      mesh->EToE[b.k][b.f]=a.k; mesh->EToF[b.k][b.f]=a.f;
    }
    i=end;
  }
  printf("proc: 0 sends 0 to proc: 0\n");
  free(faces);
}

void BuildMaps3d(Mesh *mesh) {
  printf("Hello 1002\nHello 1001\n");
  const int count=mesh->K*p_Nfaces*p_Nfp;
  mesh->vmapM=BuildIntVector(count); mesh->vmapP=BuildIntVector(count);
  for(int k=0;k<mesh->K;++k) for(int f=0;f<4;++f) for(int n=0;n<p_Nfp;++n) {
    int id=n+p_Nfp*(f+4*k), node=mesh->Fmask[f][n];
    mesh->vmapM[id]=k*p_Np+node;
    int kp=mesh->EToE[k][f], fp=mesh->EToF[k][f];
    mesh->vmapP[id]=mesh->vmapM[id];
    if(kp==k) continue;
    bool found=false;
    for(int np=0;np<p_Nfp;++np) {
      int other=mesh->Fmask[fp][np];
      double dx=mesh->x[k][node]-mesh->x[kp][other];
      double dy=mesh->y[k][node]-mesh->y[kp][other];
      double dz=mesh->z[k][node]-mesh->z[kp][other];
      if(dx*dx+dy*dy+dz*dz<NODETOL) {
        mesh->vmapP[id]=kp*p_Np+other; found=true; break;
      }
    }
    if(!found) { fprintf(stderr,"LOST NODE !!!\n"); exit(1); }
  }
}
