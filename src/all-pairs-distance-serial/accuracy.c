#define main benchmark_main
#include "main.c"
#undef main

int main(void) {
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
