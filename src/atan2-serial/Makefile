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

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fwrapv -fno-tree-vectorize -fno-tree-slp-vectorize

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
	$(CC) $(CFLAGS) -DATAN2_DRIVER_ONLY -c $< -o $@

kernels.o: main.cpp kernels.h
	$(CC) $(CFLAGS) -DATAN2_KERNEL_ONLY -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy source_control.o

run: $(program)
	$(LAUNCHER) ./$(program) 10000000 100

SOURCE_RENAMES = -Dmain=source_unused_main -Dcompute_f=source_compute_f -Dcompute_i=source_compute_i -Dcompute_s=source_compute_s -Dreference_f=source_reference_f -Dreference_i=source_reference_i -Dreference_s=source_reference_s

source_control.o: ../atan2-omp/main.cpp
	$(CC) $(CFLAGS) -Wno-unknown-pragmas $(SOURCE_RENAMES) -c $< -o $@

accuracy: check/accuracy.cpp main.cpp kernels.h source_control.o
	$(CC) $(CFLAGS) check/accuracy.cpp source_control.o -o $@

check: accuracy
	./accuracy --fixtures

.PHONY: clean run check
