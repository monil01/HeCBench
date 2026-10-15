#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = sobol.cpp sobol_gold.cpp sobol_primitives.cpp sobol_gpu.cpp
obj     = sobol.o sobol_gold.o sobol_primitives.o sobol_gpu.o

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

%.o: %.cpp sobol.h sobol_gold.h sobol_gpu.h sobol_primitives.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

accuracy: accuracy.cpp sobol_gpu.cpp sobol_gold.cpp sobol_primitives.cpp
	$(CC) $(CFLAGS) accuracy.cpp sobol_gpu.cpp sobol_gold.cpp sobol_primitives.cpp -o $@

check: accuracy
	./accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 1000000 1000 100
