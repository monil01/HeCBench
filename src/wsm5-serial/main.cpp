#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include "utils.h"
#include "kernel.h"

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  char *end_arg;
  errno=0;
  long requested=strtol(argv[1],&end_arg,10);
  if (errno || !argv[1][0] || *end_arg || requested<=0 || requested>INT_MAX) {
    fprintf(stderr,"Repeat must be a positive integer no larger than INT_MAX.\n");
    return 1;
  }
  const int repeat = requested;
  float *th, *pii, *q;
  float *qc, *qi, *qr, *qs;
  float *den, *p, *delz;
  float *rain,*rainncv;
  float *sr;
  float *snow, *snowncv;

  float delt = 10.f;
  int ims = 0, ime = 59, jms = 0, jme = 45, kms = 0, kme = 2;
  int ips = 0, ipe = 59, jps = 0, jpe = 45, kps = 0, kpe = 2;
  int d3 = (ime-ims+1) * (jme-jms+1) * (kme-kms+1) ;
  int d2 = (ime-ims+1) * (jme-jms+1) ;

  int dips = 0 ; int dipe = (ipe-ips+1) ;
  int djps = 0 ; int djpe = (jpe-jps+1) ;
  int dkps = 0 ; int dkpe = (kpe-kps+1) ;

  float rain_sum = 0, snow_sum = 0;

  long time = 0;
  FILE *capture=NULL;
  const char *capture_path=getenv("WSM5_CAPTURE");
  if (capture_path) {
    capture=fopen(capture_path,"wb");
    if (!capture) { fprintf(stderr,"Cannot open WSM5 capture.\n");return 1; }
    const int header[5]={60,46,3,repeat,15};
    if (fwrite(header,sizeof(int),5,capture)!=5) { fclose(capture);return 1; }
  }
  for (int i = 0; i < repeat; i++) {
    ALLOC3(th) ;
    ALLOC3(pii) ;
    ALLOC3(q) ;
    ALLOC3(qc) ;
    ALLOC3(qi) ;
    ALLOC3(qr) ;
    ALLOC3(qs) ;
    ALLOC3(den) ;
    ALLOC3(p) ;
    ALLOC3(delz) ;
    ALLOC2(rain) ;
    ALLOC2(rainncv) ;
    ALLOC2(sr) ;
    ALLOC2(snow) ;
    ALLOC2(snowncv) ;

    int remx = (ipe-ips+1) % XXX != 0 ? 1 : 0 ;
    int remy = (jpe-jps+1) % YYY != 0 ? 1 : 0 ;

    const int teamX = (ipe-ips+1) / XXX + remx;
    const int teamY = (jpe-jps+1) / YYY + remy;

    {
      auto start = std::chrono::steady_clock::now();

      wsm(th, pii, q, qc, qi, qr, qs, den, p, delz,
        rain, rainncv,
        sr,
        snow, snowncv,
        delt,
        dips+1 , (ipe-ips+1) , // ids, ide
        djps+1 , (jpe-jps+1) , // jds, jde
        dkps+1 , (kpe-kps+1),  // kds, kde
        dips+1 , dipe ,        // ims, ime
        djps+1 , djpe ,        // jms, jme
        dkps+1 , dkpe ,        // kms, kme
        dips+1 , dipe ,        // ips, ipe
        djps+1 , djpe ,        // jps, jpe
        dkps+1 , dkpe ,        // kps, kpe
        teamX , teamY );

      auto end = std::chrono::steady_clock::now();
      time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    }

    rain_sum = snow_sum = 0;
    for (int i = 0; i < d2; i++) {
      rain_sum += rain[i];
      snow_sum += snow[i];
    }

    // Capture all actual arrays for every fresh source repetition, after its
    // original timed region. No representative-column or cached output path.
    if (capture) {
      float *fields[15]={th,pii,q,qc,qi,qr,qs,den,p,delz,rain,rainncv,sr,snow,snowncv};
      bool ok=true;
      for (int field=0;field<15;++field) {
        const size_t count=field<10 ? d3 : d2;
        ok &= fwrite(fields[field],sizeof(float),count,capture)==count;
      }
      if (!ok) { fprintf(stderr,"WSM5 capture write failed.\n");fclose(capture);return 1; }
    }

    FREE(th) ;
    FREE(pii) ;
    FREE(q) ;
    FREE(qc) ;
    FREE(qi) ;
    FREE(qr) ;
    FREE(qs) ;
    FREE(den) ;
    FREE(p) ;
    FREE(delz) ;
    FREE(rain) ;
    FREE(rainncv) ;
    FREE(sr) ;
    FREE(snow) ;
    FREE(snowncv) ;
  }

  printf("Average kernel execution time: %lf (ms)\n", (time * 1e-6) / repeat);
  printf("Checksum: rain = %f snow = %f\n", rain_sum, snow_sum);
  if (capture && fclose(capture)!=0) return 1;
  return(0) ;
}
