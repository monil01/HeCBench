#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = nw.cpp kernels.cpp trace.cpp
obj     = nw.o kernels.o trace.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -I../nw-cuda -DTRACEBACK -fno-lto -fno-tree-vectorize -fno-tree-slp-vectorize

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h trace.h state_io.h ../nw-cuda/reference.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 16384 10 100

.PHONY: clean run check
check:
	python3 check/gates.py
