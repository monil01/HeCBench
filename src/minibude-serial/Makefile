#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp
obj     = main.o kernel.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp bude.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) accuracy $(obj) source_cpu.o

run: $(program)
	$(LAUNCHER) ./$(program) --deck ../minibude-sycl/data/bm1  --wgsize 256 --iterations 100

accuracy: accuracy.cpp kernel.o source_cpu.o bude.h source_cpu.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.o source_cpu.o -o $@

source_cpu.o: source_cpu.cpp source_cpu.h bude.h

.PHONY: run clean
