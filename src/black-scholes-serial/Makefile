#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
# The Kernels and KernelsCpu .cpp files are #included by blackScholesAnalyticEngine.cpp
# (single-TU build), so we compile only that file.
source  = blackScholesAnalyticEngine.cpp
obj     = blackScholesAnalyticEngine.o
helpers = blackScholesAnalyticEngineKernels.cpp blackScholesAnalyticEngineKernelsCpu.cpp \
          blackScholesAnalyticEngineKernels.h blackScholesAnalyticEngineKernelsCpu.h \
          blackScholesAnalyticEngineStructs.h errorFunctConsts.h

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

%.o: %.cpp $(helpers)
	$(CC) $(CFLAGS) -c $< -o $@

accuracy: accuracy.cpp $(helpers)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

check: accuracy
	./accuracy --fixtures

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 100

.PHONY: clean run check
