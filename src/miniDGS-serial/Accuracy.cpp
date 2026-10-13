#include <vector>
#include "fem.h"

/* Independent mathematical oracle: long-double component gradients followed by
   vector curls and cross-product fluxes. It never calls MaxwellsRHS3d. Its own
   field/residual state is carried through all five stages without resetting to
   the serial solution. Operators and geometry are checked separately below. */
static void require_close(long double actual,long double expected,const char *what) {
  if(!std::isfinite(actual) || !std::isfinite(expected) ||
     fabsl(actual-expected)>1.e-3L*fmaxl(1.L,fabsl(expected))) {
    fprintf(stderr,"FAIL %s: actual=%.12Lg expected=%.12Lg\n",what,actual,expected);
    exit(1);
  }
}
static void cross(const long double *a,const long double *b,long double *out) {
  out[0]=a[1]*b[2]-a[2]*b[1];
  out[1]=a[2]*b[0]-a[0]*b[2];
  out[2]=a[0]*b[1]-a[1]*b[0];
}

void CheckStage(Mesh *mesh,const float *initial,const float *initialRes,float a,float b,float h) {
  static std::vector<long double> q,res;
  static int stage=0;
  const int total=mesh->K*p_Np*p_Nfields;
  if(q.empty()) {
    q.assign(total,0); res.assign(total,0);
    for(int k=0;k<mesh->K;++k) for(int n=0;n<p_Np;++n)
      q[6*(k*p_Np+n)+5]=cosl(M_PI*(long double)mesh->x[k][n])*
        cosl(M_PI*(long double)mesh->y[k][n])*cosl(M_PI*(long double)mesh->z[k][n]);
    for(int i=0;i<total;++i) {
      require_close(initial[i],q[i],"independent initial field");
      require_close(initialRes[i],0,"initial residual");
    }
  }
  std::vector<long double> rhs(total,0);
  for(int k=0;k<mesh->K;++k) {
    const float *g=mesh->vgeo+12*k;
    for(int n=0;n<p_Np;++n) {
      long double grad[6][3]={};
      for(int c=0;c<6;++c) {
        long double ref[3]={};
        for(int j=0;j<p_Np;++j) {
          long double value=q[6*(k*p_Np+j)+c];
          ref[0]+=mesh->f_Dr[n*p_Np+j]*value;
          ref[1]+=mesh->f_Ds[n*p_Np+j]*value;
          ref[2]+=mesh->f_Dt[n*p_Np+j]*value;
        }
        for(int axis=0;axis<3;++axis)
          for(int d=0;d<3;++d) grad[c][axis]+=g[4*d+axis]*ref[d];
      }
      /* H_t = -curl E, E_t = curl H. */
      for(int c=0;c<3;++c) {
        int u=(c+1)%3,v=(c+2)%3;
        rhs[6*(k*p_Np+n)+c]=grad[3+u][v]-grad[3+v][u];
        rhs[6*(k*p_Np+n)+3+c]=grad[v][u]-grad[u][v];
      }
    }
    long double flux[p_Nfp*p_Nfaces][6];
    for(int j=0;j<p_Nfp*p_Nfaces;++j) {
      const float *s=mesh->surfinfo+7*(k*p_Nfp*p_Nfaces+j);
      int im=(int)s[0],ip=(int)s[1];
      long double normal[3]={s[4],s[5],s[6]},jumpH[3],jumpE[3];
      long double dotH=0,dotE=0;
      for(int c=0;c<3;++c) {
        jumpH[c]=s[2]*(q[ip+c]-q[im+c]);
        jumpE[c]=s[2]*(s[3]*q[ip+3+c]-q[im+3+c]);
        dotH+=normal[c]*jumpH[c]; dotE+=normal[c]*jumpE[c];
      }
      long double curlH[3],curlE[3];
      cross(normal,jumpH,curlH); cross(normal,jumpE,curlE);
      for(int c=0;c<3;++c) {
        flux[j][c]=-curlE[c]+jumpH[c]-normal[c]*dotH;
        flux[j][3+c]=curlH[c]+jumpE[c]-normal[c]*dotE;
      }
    }
    for(int c=0;c<6;++c) for(int n=0;n<p_Np;++n)
      for(int j=0;j<p_Nfp*p_Nfaces;++j)
        rhs[6*(k*p_Np+n)+c]+=mesh->f_LIFT[n*p_Nfp*p_Nfaces+j]*flux[j][c];
  }
  long double worstQ=0,worstRhs=0;
  for(int i=0;i<total;++i) {
    require_close(mesh->f_rhsQ[i],rhs[i],"stage RHS");
    res[i]=a*res[i]+h*rhs[i]; q[i]+=b*res[i];
    require_close(mesh->f_resQ[i],res[i],"stage residual");
    require_close(mesh->f_Q[i],q[i],"stage field");
    worstQ=fmaxl(worstQ,fabsl(mesh->f_Q[i]-q[i]));
    worstRhs=fmaxl(worstRhs,fabsl(mesh->f_rhsQ[i]-rhs[i]));
  }
  fprintf(stderr,"PASS independent stage %d: %d fields, max |Q error|=%.9Lg, max |RHS error|=%.9Lg\n",
          ++stage,total,worstQ,worstRhs);
}

void CheckOperators(Mesh *m) {
  /* Analytic monomial derivatives cover the complete degree-six polynomial space. */
  for(int ar=0;ar<=p_N;++ar) for(int as=0;as<=p_N-ar;++as)
    for(int at=0;at<=p_N-ar-as;++at) for(int n=0;n<p_Np;++n) {
      int exponents[3]={ar,as,at};
      const float *D[3]={m->f_Dr,m->f_Ds,m->f_Dt};
      long double xyz[3]={m->r[n],m->s[n],m->t[n]};
      for(int d=0;d<3;++d) {
        long double expected=exponents[d];
        if(exponents[d]) for(int axis=0;axis<3;++axis)
          expected*=powl(xyz[axis],exponents[axis]-(axis==d));
        long double actual=0;
        for(int j=0;j<p_Np;++j)
          actual+=D[d][n*p_Np+j]*powl(m->r[j],ar)*powl(m->s[j],as)*powl(m->t[j],at);
        require_close(actual,expected,"analytic polynomial derivative");
      }
    }
  const int fv[4][3]={{0,1,2},{0,1,3},{1,2,3},{0,2,3}};
  for(int k=0;k<m->K;++k) {
    double *pos[3]={m->GX[k],m->GY[k],m->GZ[k]};
    /* Independently use face edges and centroid to obtain outward unit normals. */
    for(int f=0;f<4;++f) {
      long double edgeA[3],edgeB[3],outward[3],normal[3];
      for(int axis=0;axis<3;++axis) {
        int va=fv[f][0],vb=fv[f][1],vc=fv[f][2];
        edgeA[axis]=pos[axis][vb]-pos[axis][va];
        edgeB[axis]=pos[axis][vc]-pos[axis][va];
        outward[axis]=(pos[axis][va]+pos[axis][vb]+pos[axis][vc])/3.L-
          (pos[axis][0]+pos[axis][1]+pos[axis][2]+pos[axis][3])/4.L;
      }
      cross(edgeA,edgeB,normal);
      long double dot=0,length=0;
      for(int axis=0;axis<3;++axis) { dot+=normal[axis]*outward[axis]; length+=normal[axis]*normal[axis]; }
      length=sqrtl(length)*(dot<0?-1:1);
      const float *surf=m->surfinfo+7*p_Nfp*(f+4*k);
      for(int axis=0;axis<3;++axis) require_close(surf[4+axis],normal[axis]/length,"normal");
      int kp=m->EToE[k][f],fp=m->EToF[k][f];
      if(m->EToE[kp][fp]!=k || m->EToF[kp][fp]!=f) { fprintf(stderr,"FAIL reciprocal face map\n"); exit(1); }
      for(int n=0;n<p_Nfp;++n) {
        int id=n+p_Nfp*(f+4*k),im=m->vmapM[id],ip=m->vmapP[id];
        int nm=im%p_Np,np=ip%p_Np;
        require_close(m->x[im/p_Np][nm],m->x[ip/p_Np][np],"face x");
        require_close(m->y[im/p_Np][nm],m->y[ip/p_Np][np],"face y");
        require_close(m->z[im/p_Np][nm],m->z[ip/p_Np][np],"face z");
      }
    }
    /* Affine coordinate fields must differentiate to the physical identity. */
    double **coords[3]={m->x,m->y,m->z};
    for(int n=0;n<p_Np;++n) {
      long double weights[4]={-(m->r[n]+m->s[n]+m->t[n]+1.L)/2,
        (1.L+m->r[n])/2,(1.L+m->s[n])/2,(1.L+m->t[n])/2};
      for(int axis=0;axis<3;++axis) {
        long double expected=0;
        for(int v=0;v<4;++v) expected+=weights[v]*pos[axis][v];
        require_close(coords[axis][k][n],expected,"barycentric coordinate");
      }
    }
    for(int n=0;n<p_Np;++n) for(int component=0;component<3;++component) {
      long double ref[3]={};
      for(int j=0;j<p_Np;++j) {
        ref[0]+=m->f_Dr[n*p_Np+j]*coords[component][k][j];
        ref[1]+=m->f_Ds[n*p_Np+j]*coords[component][k][j];
        ref[2]+=m->f_Dt[n*p_Np+j]*coords[component][k][j];
      }
      for(int axis=0;axis<3;++axis) {
        long double actual=0;
        for(int d=0;d<3;++d) actual+=m->vgeo[12*k+4*d+axis]*ref[d];
        require_close(actual,axis==component?1:0,"physical coordinate gradient");
      }
    }
  }
  fprintf(stderr,"PASS analytic operators, physical geometry and reciprocal face maps (%d elements)\n",m->K);
}
