#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
INPUT ?= ../mcpr-cuda/alphas.csv

program = main
source  = main.cpp
obj     = main.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h reference.h io.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) $(INPUT) 10

accuracy: accuracy.cpp kernels.h reference.h io.h Makefile
	$(CC) $(CFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy

.PHONY: clean run check
