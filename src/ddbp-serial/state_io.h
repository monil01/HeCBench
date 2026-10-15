#ifndef DDBP_STATE_IO_H
#define DDBP_STATE_IO_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static inline void *ddbp_alloc(size_t bytes) {
  void *p=malloc(bytes);if(!p){perror("DDBP allocation");exit(1);}return p;
}
static inline void ddbp_write(FILE*f,const double*p,size_t n) {
  if(fwrite(p,sizeof(double),n,f)!=n){fprintf(stderr,"DDBP state write failed\n");exit(1);}
}
// Optional state only AFTER the unchanged native timer finishes. All fields,
// not a checksum stand-in; exact source CPU and independent math consume it.
static inline void ddbp_dump(const uint64_t *dims,const double *geometry,
 const double *volume,const double *raw,const double *integrated,
 const double *slice,const double *detX,const double *detY,const double *detZ,
 const double *objX,const double *objY,const double *objZ,
 const double *mapX,const double *mapY,const double *rotY,const double *rotZ,
 const double *tubeAngle,const double *detAngle) {
  const char *path=getenv("DDBP_STATE_DUMP");if(!path)return;
  FILE*f=fopen(path,"wb");if(!f){perror("DDBP state");exit(1);}
  if(fwrite(dims,sizeof(uint64_t),7,f)!=7){fprintf(stderr,"DDBP header write failed\n");exit(1);}
  ddbp_write(f,geometry,8);
  size_t nx=dims[0],ny=dims[1],nz=dims[2],dx=dims[3],dy=dims[4],np=dims[5];
  ddbp_write(f,volume,nx*ny*nz);ddbp_write(f,raw,dx*dy*np);
  ddbp_write(f,integrated,(dx+1)*(dy+1)*np);
  ddbp_write(f,slice,(nx+1)*(ny+1));
  ddbp_write(f,detX,dx+1);ddbp_write(f,detY,dy+1);ddbp_write(f,detZ,dy+1);
  ddbp_write(f,objX,nx+1);ddbp_write(f,objY,ny+1);ddbp_write(f,objZ,nz);
  ddbp_write(f,mapX,(dx+1)*(dy+1));ddbp_write(f,mapY,dy+1);
  ddbp_write(f,rotY,dy+1);ddbp_write(f,rotZ,dy+1);
  ddbp_write(f,tubeAngle,np);ddbp_write(f,detAngle,np);
  if(fclose(f)){perror("DDBP state close");exit(1);}
}
#endif
