#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
helpers = permutation_testing.cpp utils.cpp statistical_test.cpp \
          bzip/blocksort.cpp bzip/bzlib.cpp bzip/compress.cpp bzip/crctable.cpp \
          bzip/decompress.cpp bzip/huffman.cpp bzip/randtable.cpp
source  = main.cpp gpu_permutation_testing.cpp $(helpers)
obj     = $(source:.cpp=.o)

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off \
           -DPERMUTATE_DATA_PATH='"$(abspath .data/test_data/truerand_1bit.bin)"'

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp header.h kernel_functions.hpp device_functions.hpp bzip/bzlib.h bzip/bzlib_private.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

accuracy: accuracy.cpp gpu_permutation_testing.cpp $(helpers) header.h kernel_functions.hpp device_functions.hpp
	$(CC) $(CFLAGS) accuracy.cpp $(helpers) -ldl -o $@ $(LDFLAGS)

check: accuracy
	./accuracy

run: $(program)
	$(LAUNCHER) ./$(program) ../permutate-cuda/test_data/truerand_1bit.bin

.PHONY: clean run check
