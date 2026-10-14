#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = meshBasis.cpp main.cpp
obj     = meshBasis.o main.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../axhelm-cuda -Ddfloat=float -Ddlong=int

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

# Installed sequential reference archives avoid threaded BLAS alternatives.
NETLIB_DIR ?= /usr/lib/$(shell $(CC) -dumpmachine)
LDLIBS = $(NETLIB_DIR)/lapack/liblapack.a $(NETLIB_DIR)/blas/libblas.a -lgfortran

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS) $(LDLIBS)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

main.o: axhelmSerial.hpp meshBasis.hpp ../axhelm-cuda/axhelmReference.cpp
meshBasis.o: meshBasis.hpp meshNodesTet3D.h

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1 8000 100
	$(LAUNCHER) ./$(program) 3 8000 100
