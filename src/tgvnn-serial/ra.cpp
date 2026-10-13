// Host RA file I/O, based on the original David Smith RA helper.
#include "ra.h"

static void transfer(int fd, void *buffer, uint64_t size, bool writing) {
    uint8_t *cursor = (uint8_t*)buffer;
    while(size) {
        size_t chunk = size < RA_MAX_BYTES ? size : RA_MAX_BYTES;
        ssize_t done = writing ? write(fd,cursor,chunk) : read(fd,cursor,chunk);
        if(done<0 && errno==EINTR) continue;
        if(done<=0) errx(1,"RA %s failed or truncated",writing?"write":"read");
        cursor += done; size -= done;
    }
}
int ra_read(ra_t *a,const char *path) {
    int fd=open(path,O_RDONLY);
    if(fd<0) err(1,"unable to open %s for reading",path);
    uint64_t magic;
    transfer(fd,&magic,8,false);
    transfer(fd,&a->flags,8,false);
    transfer(fd,&a->eltype,8,false);
    transfer(fd,&a->elbyte,8,false);
    transfer(fd,&a->size,8,false);
    transfer(fd,&a->ndims,8,false);
    if(magic!=RA_MAGIC_NUMBER || a->flags!=0 || a->ndims==0 || a->ndims>16 || a->elbyte==0)
        errx(1,"unsupported RA header in %s",path);
    a->dims=(uint64_t*)malloc(a->ndims*8);
    if(!a->dims) errx(1,"RA dimensions allocation failed");
    transfer(fd,a->dims,a->ndims*8,false);
    uint64_t bytes=a->elbyte;
    for(uint64_t k=0;k<a->ndims;++k) {
        if(a->dims[k]==0 || bytes>SIZE_MAX/a->dims[k])
            errx(1,"invalid RA dimensions in %s",path);
        bytes*=a->dims[k];
    }
    if(bytes!=a->size) errx(1,"RA size mismatch in %s",path);
    a->data=(uint8_t*)malloc(a->size);
    if(!a->data) errx(1,"RA data allocation failed");
    transfer(fd,a->data,a->size,false);
    close(fd);
    return 0;
}
int ra_write(ra_t *a,const char *path) {
    int fd=open(path,O_WRONLY|O_TRUNC|O_CREAT,0644);
    if(fd<0) err(1,"unable to open %s for writing",path);
    transfer(fd,&RA_MAGIC_NUMBER,8,true);
    transfer(fd,&a->flags,8,true);
    transfer(fd,&a->eltype,8,true);
    transfer(fd,&a->elbyte,8,true);
    transfer(fd,&a->size,8,true);
    transfer(fd,&a->ndims,8,true);
    transfer(fd,a->dims,a->ndims*8,true);
    transfer(fd,a->data,a->size,true);
    if(close(fd)<0) err(1,"RA close failed");
    return 0;
}
void ra_free(ra_t *a) { free(a->data); free(a->dims); }

