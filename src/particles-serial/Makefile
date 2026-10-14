#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = bitonicSort.cpp main.cpp particles.cpp
obj     = bitonicSort.o main.o particles.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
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

main.o: particles.h
bitonicSort.o: bitonicSort_kernels.cpp particles.h
particles.o: particles_kernels.cpp particles.h
$(obj): Makefile

accuracy: accuracy.cpp source_cpu.h particles.h particles.cpp particles_kernels.cpp bitonicSort.o
	$(CC) $(CFLAGS) accuracy.cpp bitonicSort.o -o $@

check: accuracy
	./accuracy

trajectory_check: trajectory_check.cpp source_cpu.h particles.h
	$(CC) $(CFLAGS) trajectory_check.cpp -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 10000
