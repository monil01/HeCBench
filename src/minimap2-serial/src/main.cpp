#include <cstdio>
#include "datatypes.h"
#include "host_data_io.h"
#include "host_kernel.h"

int main(int argc, char *argv[]) {
    FILE *in;
    FILE *out;
    if (argc == 1) {
        in = stdin;
        out = stdout;
    } else if (argc == 3) {
        in = fopen(argv[1], "r");
        out = fopen(argv[2], "w");
        if (in == nullptr || out == nullptr) {
          fprintf(stderr, "ERROR: failed to open the input or output file\n");
          return 1;
        }
    } else {
        fprintf(stderr, "ERROR: %s [infile] [outfile]\n", argv[0]);
        return 1;
    }

    for (call_t call = read_call(in);
            call.n != ANCHOR_NULL;
            call = read_call(in)) {
        return_t ret;
        host_chain_kernel(call, ret);
        print_return(out, ret);
    }

    if (argc == 3) {
        fclose(in);
        fclose(out);
    }

    return 0;
}
