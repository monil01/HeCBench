#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = block.cpp main.cpp
obj     = block.o main.o shrUtils.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off -I../boxfilter-sycl

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

main.o: kernel.cpp permutations.h dds.h block.h
shrUtils.o: ../boxfilter-sycl/shrUtils.cpp ../boxfilter-sycl/shrUtils.h
	$(CC) $(CFLAGS) -c $< -o $@

accuracy: accuracy.cpp kernel.cpp block.cpp block.h dds.h permutations.h
	$(CC) $(CFLAGS) accuracy.cpp block.cpp shrUtils.o -o $@

check: shrUtils.o accuracy
	./accuracy

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) data/lena_std.ppm data/lena_ref.dds 100
	$(LAUNCHER) ./$(program) data/teapot512_std.ppm data/teapot512_ref.dds 100
