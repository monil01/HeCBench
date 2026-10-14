#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = bondsEngine.cpp
obj     = bondsEngine.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I.

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 100

# Included implementation fragments require the parent translation unit.
bondsEngine.o: $(wildcard *.h *.cpp) Makefile

accuracy: accuracy.cpp bondsEngine.cpp bondsKernelsGpu.cpp bondsKernelsCpu.cpp
	$(CC) $(CFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy
