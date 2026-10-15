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

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-lto -fno-tree-vectorize -fno-tree-slp-vectorize -fno-tree-loop-distribute-patterns

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h types.h state_io.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 

.PHONY: clean run check
check:
	python3 check/gates.py
