#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = hybridsort.c mergesort.c bucketsort.c
obj     = hybridsort.o mergesort.o bucketsort.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -DOUTPUT -DTIMER -fno-tree-vectorize -fno-tree-slp-vectorize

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

%.o: %.c bucketsort.h mergesort.h kernel_histogram.h kernel_bucketcount.h kernel_bucketprefix.h kernel_bucketsort.h kernel_mergeSortPass.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) r
