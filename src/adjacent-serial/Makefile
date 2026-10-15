#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp
obj     = main.o kernels.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-tree-vectorize -fno-tree-slp-vectorize

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

main.o: main.cpp kernels.h state_io.h
	$(CC) $(CFLAGS) -DADJACENT_DRIVER_ONLY -c $< -o $@

kernels.o: main.cpp kernels.h
	$(CC) $(CFLAGS) -DADJACENT_KERNEL_ONLY -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 100000000 1000

accuracy: check/accuracy.cpp kernels.o kernels.h
	$(CC) $(CFLAGS) check/accuracy.cpp kernels.o -o $@

check: accuracy
	./accuracy --fixtures

.PHONY: clean run check
