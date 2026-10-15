#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernels.cpp
obj     = main.o kernels.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -DDEBUG -fno-tree-vectorize -fno-tree-slp-vectorize

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 8388608 100

accuracy: check/accuracy.cpp kernels.o kernels.h
	$(CC) $(CFLAGS) check/accuracy.cpp kernels.o -o $@

check: accuracy
	./accuracy --fixtures

.PHONY: clean run check
