#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include "../../main.h"
#include "file.h"
static int integer(FILE* f,int* value) {
  char word[64];if(fscanf(f,"%63s",word)!=1)return -1;
  errno=0;char* end;long v=strtol(word,&end,10);
  if(errno||*end||v<INT_MIN||v>INT_MAX)return -1;
  *value=(int)v;return 0;
}
static int parameters(FILE* f,int* t,int* s,int* move,fp* alpha) {
  char word[64];
  if(integer(f,t)||integer(f,s)||integer(f,move)||fscanf(f,"%63s",word)!=1)return -1;
  errno=0;char* end;float v=strtof(word,&end);
  if(errno||*end||!isfinite(v)||v<0||v>1||*t!=25||*s<25||*s>100||*move<1||*move>2*(*s)+1)return -1;
  *alpha=v;return 0;
}
int read_parameters(const char* filename,int* t,int* s,int* move,fp* alpha) {
  FILE* f=fopen(filename,"rb");if(!f)return -1;
  int status=parameters(f,t,s,move,alpha);fclose(f);return status;
}
int read_header(const char* filename,int* endo,int* epi) {
  FILE* f=fopen(filename,"rb");if(!f)return -1;
  int t,s,move;fp alpha;
  int status=parameters(f,&t,&s,&move,&alpha)||integer(f,endo)||integer(f,epi);
  if(!status&&(*endo<=0||*epi<=0||*endo>1024||*epi>1024))status=-1;
  fclose(f);return status?-1:0;
}
int read_data(const char* filename,int n,int* row,int* col,int m,int* row2,int* col2) {
  FILE* f=fopen(filename,"rb");if(!f)return -1;
  int t,s,move,n2,m2;fp alpha;
  int status=parameters(f,&t,&s,&move,&alpha)||integer(f,&n2)||integer(f,&m2)||n2!=n||m2!=m;
  for(int p=0;p<n&&!status;++p)status=integer(f,&row[p]);
  for(int p=0;p<n&&!status;++p)status=integer(f,&col[p]);
  for(int p=0;p<m&&!status;++p)status=integer(f,&row2[p]);
  for(int p=0;p<m&&!status;++p)status=integer(f,&col2[p]);
  char extra;if(!status&&fscanf(f," %c",&extra)!=EOF)status=-1;
  fclose(f);return status?-1:0;
}
int
write_data(
    const char* filename,
    int frameNo,
    int frames_processed,
    int endoPoints,
    int* input_a,
    int* input_b,
    int epiPoints,
    int* input_2a,
    int* input_2b){

  //================================================================================80
  //  VARIABLES
  //================================================================================80

  FILE* fid;
  int i,j;

  //================================================================================80
  //  OPEN FILE FOR READING
  //================================================================================80

  fid = fopen(filename, "w+");
  if( fid == NULL ){
    printf( "The file was not opened for writing\n" );
    return -1;
  }

  //================================================================================80
  //  WRITE VALUES TO THE FILE
  //================================================================================80
  fprintf(fid, "Total AVI Frames: %d\n", frameNo);  
  fprintf(fid, "Frames Processed: %d\n", frames_processed);  
  fprintf(fid, "endoPoints: %d\n", endoPoints);
  fprintf(fid, "epiPoints: %d", epiPoints);
  for(j=0; j<frames_processed;j++)
  {
    fprintf(fid, "\n---Frame %d---",j);
    fprintf(fid, "\n--endo--\n");
    for(i=0; i<endoPoints; i++){
      fprintf(fid, "%d\t", input_a[j+i*frameNo]);
    }
    fprintf(fid, "\n");
    for(i=0; i<endoPoints; i++){
      // if(input_b[j*size+i] > 2000) input_b[j*size+i]=0;
      fprintf(fid, "%d\t", input_b[j+i*frameNo]);
    }
    fprintf(fid, "\n--epi--\n");
    for(i=0; i<epiPoints; i++){
      //if(input_2a[j*size_2+i] > 2000) input_2a[j*size_2+i]=0;
      fprintf(fid, "%d\t", input_2a[j+i*frameNo]);
    }
    fprintf(fid, "\n");
    for(i=0; i<epiPoints; i++){
      //if(input_2b[j*size_2+i] > 2000) input_2b[j*size_2+i]=0;
      fprintf(fid, "%d\t", input_2b[j+i*frameNo]);
    }
  }

  int failed = ferror(fid);
  if (fclose(fid) != 0) failed = 1;
  return failed ? -1 : 0;
}
