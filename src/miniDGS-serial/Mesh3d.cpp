#include "fem.h"
#include <climits>

Mesh *ReadMesh3d(char *filename) {
  FILE *fp = fopen(filename, "r");
  if (!fp) { perror(filename); exit(1); }
  Mesh *mesh = (Mesh*)calloc(1,sizeof(Mesh));
  char buf[BUFSIZ];
  for(int n=0;n<6;++n)
    if(!fgets(buf,sizeof(buf),fp)) { fprintf(stderr,"Invalid mesh header\n"); exit(1); }
  if(!fgets(buf,sizeof(buf),fp) || sscanf(buf,"%d %d",&mesh->Nv,&mesh->K)!=2 ||
     mesh->Nv<=0 || mesh->K<=0 || mesh->K>INT_MAX/(p_Np*p_Nfields)) {
    fprintf(stderr,"Invalid mesh dimensions\n"); exit(1);
  }
  mesh->Nverts=4; mesh->Nfaces=4; mesh->Nedges=6;
  mesh->procid=0; mesh->nprocs=1;
  double *VX=BuildVector(mesh->Nv), *VY=BuildVector(mesh->Nv), *VZ=BuildVector(mesh->Nv);
  if(!fgets(buf,sizeof(buf),fp) || !fgets(buf,sizeof(buf),fp)) {
    fprintf(stderr,"Invalid mesh vertex section\n"); exit(1);
  }
  for(int n=0;n<mesh->Nv;++n) {
    if(!fgets(buf,sizeof(buf),fp) || sscanf(buf,"%*d %lf %lf %lf",VX+n,VY+n,VZ+n)!=3) {
      fprintf(stderr,"Invalid mesh vertex\n"); exit(1);
    }
  }
  if(!fgets(buf,sizeof(buf),fp) || !fgets(buf,sizeof(buf),fp)) {
    fprintf(stderr,"Invalid mesh element section\n"); exit(1);
  }
  mesh->EToV=BuildIntMatrix(mesh->K,4);
  mesh->GX=BuildMatrix(mesh->K,4); mesh->GY=BuildMatrix(mesh->K,4); mesh->GZ=BuildMatrix(mesh->K,4);
  for(int k=0;k<mesh->K;++k) {
    int *v=mesh->EToV[k];
    if(!fgets(buf,sizeof(buf),fp) || sscanf(buf,"%*d %*d %*d %d %d %d %d",v,v+1,v+2,v+3)!=4) {
      fprintf(stderr,"Invalid mesh element\n"); exit(1);
    }
    for(int j=0;j<4;++j) {
      --v[j];
      if(v[j]<0 || v[j]>=mesh->Nv) { fprintf(stderr,"Invalid vertex index\n"); exit(1); }
      mesh->GX[k][j]=VX[v[j]]; mesh->GY[k][j]=VY[v[j]]; mesh->GZ[k][j]=VZ[v[j]];
    }
  }
  free(VX); free(VY); free(VZ); fclose(fp);
  return mesh;
}

void GeometricFactors3d(Mesh *mesh, int k,
		      double *drdx, double *dsdx, double *dtdx, 
		      double *drdy, double *dsdy, double *dtdy, 
		      double *drdz, double *dsdz, double *dtdz, 
		      double *J){

  double x1 = mesh->GX[k][0], y1 =  mesh->GY[k][0], z1 =  mesh->GZ[k][0];
  double x2 = mesh->GX[k][1], y2 =  mesh->GY[k][1], z2 =  mesh->GZ[k][1];
  double x3 = mesh->GX[k][2], y3 =  mesh->GY[k][2], z3 =  mesh->GZ[k][2];
  double x4 = mesh->GX[k][3], y4 =  mesh->GY[k][3], z4 =  mesh->GZ[k][3];
  
  /* compute geometric factors of the following afine map */
  /* x = 0.5*( (-1-r-s-t)*x1 + (1+r)*x2 + (1+s)*x3 + (1+t)*x4) */
  /* y = 0.5*( (-1-r-s-t)*y1 + (1+r)*y2 + (1+s)*y3 + (1+t)*y4) */
  /* z = 0.5*( (-1-r-s-t)*z1 + (1+r)*z2 + (1+s)*z3 + (1+t)*z4) */

  double dxdr = (x2-x1)/2,  dxds = (x3-x1)/2, dxdt = (x4-x1)/2;
  double dydr = (y2-y1)/2,  dyds = (y3-y1)/2, dydt = (y4-y1)/2;
  double dzdr = (z2-z1)/2,  dzds = (z3-z1)/2, dzdt = (z4-z1)/2;

  *J = 
     dxdr*(dyds*dzdt-dzds*dydt) 
    -dydr*(dxds*dzdt-dzds*dxdt) 
    +dzdr*(dxds*dydt-dyds*dxdt);

  *drdx  =  (dyds*dzdt - dzds*dydt)/(*J);
  *drdy  = -(dxds*dzdt - dzds*dxdt)/(*J);
  *drdz  =  (dxds*dydt - dyds*dxdt)/(*J);
   	       	    	             
  *dsdx  = -(dydr*dzdt - dzdr*dydt)/(*J);
  *dsdy  =  (dxdr*dzdt - dzdr*dxdt)/(*J);
  *dsdz  = -(dxdr*dydt - dydr*dxdt)/(*J);
   	       	    	             
  *dtdx  =  (dydr*dzds - dzdr*dyds)/(*J);
  *dtdy  = -(dxdr*dzds - dzdr*dxds)/(*J);
  *dtdz  =  (dxdr*dyds - dydr*dxds)/(*J);
  
  if(*J<1e-10)
    printf("warning: J = %lg\n", *J);
  
}

void Normals3d(Mesh *mesh, int k, 
	       double *nx, double *ny, double *nz, double *sJ){
  
  int f;

  double drdx, dsdx, dtdx;
  double drdy, dsdy, dtdy;
  double drdz, dsdz, dtdz;
  double J;

  GeometricFactors3d(mesh, k,
		     &drdx, &dsdx, &dtdx, 
		     &drdy, &dsdy, &dtdy, 
		     &drdz, &dsdz, &dtdz, 
		     &J);

  nx[0] = -dtdx; nx[1] = -dsdx; nx[2] =  drdx + dsdx + dtdx; nx[3] = -drdx;
  ny[0] = -dtdy; ny[1] = -dsdy; ny[2] =  drdy + dsdy + dtdy; ny[3] = -drdy;
  nz[0] = -dtdz; nz[1] = -dsdz; nz[2] =  drdz + dsdz + dtdz; nz[3] = -drdz;
    
  for(f=0;f<4;++f){
    sJ[f] = sqrt(nx[f]*nx[f]+ny[f]*ny[f]+nz[f]*nz[f]);
    nx[f] /= sJ[f];
    ny[f] /= sJ[f];
    nz[f] /= sJ[f];
    sJ[f] *= J;
  }
}

void DestroyMesh(Mesh *m) {
  DestroyIntMatrix(m->EToV); DestroyIntMatrix(m->EToE); DestroyIntMatrix(m->EToF);
  DestroyIntMatrix(m->EToP); DestroyIntMatrix(m->Fmask);
  DestroyMatrix(m->GX); DestroyMatrix(m->GY); DestroyMatrix(m->GZ);
  DestroyMatrix(m->Dr); DestroyMatrix(m->Ds); DestroyMatrix(m->Dt); DestroyMatrix(m->LIFT);
  DestroyMatrix(m->x); DestroyMatrix(m->y); DestroyMatrix(m->z);
  free(m->r); free(m->s); free(m->t);
  free(m->vmapM); free(m->vmapP);
  free(m->rk4a); free(m->rk4b); free(m->rk4c);
  free(m->f_Dr); free(m->f_Ds); free(m->f_Dt); free(m->f_LIFT);
  free(m->vgeo); free(m->surfinfo); free(m->f_Q); free(m->f_rhsQ); free(m->f_resQ);
  free(m);
}
