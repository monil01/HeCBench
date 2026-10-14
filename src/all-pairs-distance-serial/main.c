/* Serial reference for the Payne/Sinnott-Armstrong/Moore all-pairs kernel.
 * All three CUDA reductions are exact integer Hamming sums (at most4096);
 * serial accumulation replaces atomics/shared-tree/CUB block reduction.
 * No result is reused between repetitions or between the three variants. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define INSTANCES 224
#define ATTRIBUTES 4096

static void hamming(const unsigned char *data, int *distance) {
    for (int gx=0; gx<INSTANCES; ++gx)
        for (int gy=0; gy<INSTANCES; ++gy) {
            int sum=0;
            for (int k=0; k<ATTRIBUTES; ++k)
                sum += data[gx*ATTRIBUTES+k] != data[gy*ATTRIBUTES+k];
            distance[gx*INSTANCES+gy]=sum;
        }
}
/* Independent source CPU reference: int data, transposed output indexing. */
static void cpu(const int *data, int *distance) {
    for (int i=0; i<INSTANCES; ++i)
        for (int j=0; j<INSTANCES; ++j)
            for (int k=0; k<ATTRIBUTES; ++k)
                distance[i+INSTANCES*j] +=
                    data[i*ATTRIBUTES+k] != data[j*ATTRIBUTES+k];
}
static double seconds(struct timespec begin, struct timespec end) {
    return end.tv_sec-begin.tv_sec + (end.tv_nsec-begin.tv_nsec)*1e-9;
}
int main(int argc, char **argv) {
    if (argc!=2) { fprintf(stderr,"Usage: %s <iterations>\n",argv[0]); return 1; }
    char *end;
    long requested=strtol(argv[1],&end,10);
    if (*end || end==argv[1] || requested<=0 || requested>2147483647L) return 1;
    int iterations=(int)requested;
    int *data=malloc(INSTANCES*ATTRIBUTES*sizeof *data);
    unsigned char *bytes=malloc(INSTANCES*ATTRIBUTES);
    int *reference=calloc(INSTANCES*INSTANCES,sizeof *reference);
    int *distance=malloc(INSTANCES*INSTANCES*sizeof *distance);
    if (!data || !bytes || !reference || !distance) {
        free(data); free(bytes); free(reference); free(distance); return 1;
    }
    srand(2);
    for (int i=0; i<ATTRIBUTES; ++i)
        for (int j=0; j<INSTANCES; ++j)
            data[i+ATTRIBUTES*j]=bytes[i+ATTRIBUTES*j]=random()%3;
    struct timespec begin,endtime;
    clock_gettime(CLOCK_MONOTONIC,&begin);
    cpu(data,reference);
    clock_gettime(CLOCK_MONOTONIC,&endtime);
    printf("CPU time: %f (us)\n",seconds(begin,endtime)*1e6);
    int failed=0;
    for (int variant=0; variant<3; ++variant) {
        clock_gettime(CLOCK_MONOTONIC,&begin);
        for (int repeat=0; repeat<iterations; ++repeat) {
            memset(distance,0,INSTANCES*INSTANCES*sizeof *distance);
            hamming(bytes,distance);
        }
        clock_gettime(CLOCK_MONOTONIC,&endtime);
        printf("Average kernel execution time: %f (us)\n",
               seconds(begin,endtime)*1e6/iterations);
        int mismatch=memcmp(reference,distance,INSTANCES*INSTANCES*sizeof *distance)!=0;
        failed |= mismatch;
        puts(mismatch ? "FAIL" : "PASS");
        fflush(stdout);
    }
    free(data); free(bytes); free(reference); free(distance);
    return failed ? 1 : 0;
}
