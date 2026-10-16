#define main benchmark_main
#include "main.c"
#undef main
#include <stdint.h>

static void need(int ok,const char *why) {
    if (!ok) { fprintf(stderr,"FAIL actual capture: %s\n",why); exit(2); }
}
struct independent_rng { uint32_t ring[344]; uint64_t pos; };
static void seed_rng(struct independent_rng *r,unsigned seed) {
    r->ring[0]=seed; r->pos=344;
    for (int i=1;i<31;++i) r->ring[i]=(uint64_t)16807*r->ring[i-1]%2147483647;
    for (int i=31;i<34;++i) r->ring[i]=r->ring[i-31];
    for (int i=34;i<344;++i) r->ring[i]=r->ring[i-31]+r->ring[i-3];
}
static unsigned next_rng(struct independent_rng *r) {
    uint32_t value=r->ring[(r->pos-31)%344]+r->ring[(r->pos-3)%344];
    r->ring[r->pos%344]=value; ++r->pos; return value>>1;
}
static unsigned count_bits(uint64_t bits) {
    unsigned n=0; while (bits) { bits&=bits-1; ++n; } return n;
}
static void read_exact(FILE *f,void *data,size_t width,size_t count) {
    need(fread(data,width,count,f)==count,"complete field read");
}
static int actual_capture(const char *path) {
    FILE *f=fopen(path,"rb"); need(f!=NULL,"open");
    uint64_t h[8]; read_exact(f,h,sizeof(h),1);
    need(h[0]==0x41504431 && h[1]==1 && h[2]==INSTANCES && h[3]==ATTRIBUTES &&
        h[4]>=1 && h[4]<=2147483647 && h[5]==3 &&
        h[6]==INSTANCES*ATTRIBUTES && h[7]==INSTANCES*INSTANCES,"schema and original dimensions");
    unsigned char *bytes=malloc((size_t)h[6]);
    int *input=malloc((size_t)h[6]*sizeof(*input));
    int *reference=malloc((size_t)h[7]*sizeof(*reference));
    int *source=calloc((size_t)h[7],sizeof(*source));
    int *math=malloc((size_t)h[7]*sizeof(*math));
    int *observed=malloc((size_t)h[7]*sizeof(*observed));
    uint64_t *masks=calloc((size_t)INSTANCES*3*(ATTRIBUTES/64),sizeof(*masks));
    need(bytes && input && reference && source && math && observed && masks,"allocations");
    read_exact(f,bytes,1,h[6]); read_exact(f,input,sizeof(*input),h[6]);
    read_exact(f,reference,sizeof(*reference),h[7]);
    struct independent_rng rng; seed_rng(&rng,1);
    const unsigned known[]={1804289383,846930886,1681692777,1714636915,1957747793};
    for (unsigned i=0;i<sizeof(known)/sizeof(*known);++i) need(next_rng(&rng)==known[i],"known independent RNG vector");
    seed_rng(&rng,2);
    for (int attr=0;attr<ATTRIBUTES;++attr) for (int row=0;row<INSTANCES;++row) {
        size_t at=(size_t)row*ATTRIBUTES+attr;
        unsigned value=next_rng(&rng)%3;
        need(bytes[at]==value && input[at]==(int)value,"EVERY actual RNG value and byte/int encoding");
        masks[((size_t)row*3+value)*(ATTRIBUTES/64)+attr/64]|=UINT64_C(1)<<(attr%64);
    }
    cpu(input,source);
    for (int a=0;a<INSTANCES;++a) for (int b=0;b<INSTANCES;++b) {
        unsigned equal=0;
        for (int value=0;value<3;++value) for (int word=0;word<ATTRIBUTES/64;++word)
            equal+=count_bits(masks[((size_t)a*3+value)*(ATTRIBUTES/64)+word] &
                              masks[((size_t)b*3+value)*(ATTRIBUTES/64)+word]);
        size_t at=(size_t)a*INSTANCES+b;
        math[at]=ATTRIBUTES-(int)equal;
        need(reference[at]==source[at] && reference[at]==math[at],"ALL captured CPU values vs original CPU and independent ternary intersection");
    }
    for (unsigned variant=0;variant<3;++variant) {
        uint64_t record[3]; read_exact(f,record,sizeof(record),1);
        need(record[0]==variant && record[1]==h[4] && record[2]==(variant+1)*h[4],"ALL variants and physical call count");
        read_exact(f,observed,sizeof(*observed),h[7]);
        for (size_t at=0;at<h[7];++at)
            need(observed[at]==source[at] && observed[at]==math[at],"EVERY actual variant output vs source CPU and exact integer Hamming");
    }
    need(fgetc(f)==EOF && !ferror(f),"exact EOF"); need(fclose(f)==0,"close");
    need(hamming_calls()==0,"artifact checker did not execute production kernel");
    printf("PASS actual inputs=%llu all3matrices=%llu repeat=%llu sourceCPU/exact-ternary-intersection/independent-RNG bits=exact\n",
        (unsigned long long)h[6],(unsigned long long)(3*h[7]),(unsigned long long)h[4]);
    free(bytes); free(input); free(reference); free(source); free(math); free(observed); free(masks);
    return 0;
}

int main(int argc,char **argv) {
    if (argc==3 && strcmp(argv[1],"--capture")==0) return actual_capture(argv[2]);
    if (argc!=1) return 1;
    unsigned char *input=malloc(INSTANCES*ATTRIBUTES);
    int *distance=malloc(INSTANCES*INSTANCES*sizeof *distance);
    if (!input || !distance) { free(input); free(distance); return 1; }
    size_t checked=0;
    for (int pattern=0; pattern<3; ++pattern) {
        for (int row=0; row<INSTANCES; ++row)
            for (int attr=0; attr<ATTRIBUTES; ++attr)
                input[row*ATTRIBUTES+attr]=pattern==0 ? 0 :
                    pattern==1 ? (row+attr)%3 : (attr<1024 ? row%2 : 2);
        hamming(input,distance);
        for (int row=0; row<INSTANCES; ++row)
            for (int col=0; col<INSTANCES; ++col) {
                int expected=pattern==0 ? 0 : pattern==1 ?
                    (row%3==col%3 ? 0 : ATTRIBUTES) :
                    (row%2==col%2 ? 0 : 1024);
                if (distance[row*INSTANCES+col]!=expected) {
                    fprintf(stderr,"FAIL pattern%d row%d col%d\n",pattern,row,col);
                    free(input); free(distance); return 1;
                }
                ++checked;
            }
    }
    free(input); free(distance);
    printf("PASS %zu independent closed-form Hamming outputs\n",checked);
    return 0;
}
