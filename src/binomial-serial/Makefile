#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = kernel.cpp main.cpp reference.cpp
obj     = kernel.o main.o reference.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp realtype.h binomialOptions.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

accuracy: accuracy.cpp kernel.cpp reference.cpp realtype.h binomialOptions.h
	$(CC) $(CFLAGS) -DBINOMIAL_PHASE_AUDIT accuracy.cpp kernel.cpp reference.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 

.PHONY: clean run check
