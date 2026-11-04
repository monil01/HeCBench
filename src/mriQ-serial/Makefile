#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp file.cc
obj     = main.o file.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-tree-vectorize -fno-tree-slp-vectorize

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3 -ffast-math
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

main.o: main.cpp computeQ.cpp file.h
	$(CC) $(CFLAGS) -c $< -o $@

file.o: file.cc file.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) computeQ.o

run: $(program)
	$(LAUNCHER) ./$(program) data/datasets/128x128x128/input/128x128x128.bin output_128
