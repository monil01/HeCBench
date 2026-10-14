#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp cpu.cpp
obj     = main.o cpu.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off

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
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 

# Included implementation fragments require the parent translation unit.
main.o: $(wildcard *.h *.cpp) Makefile

accuracy: accuracy.cpp reference.h main.cpp kernel.cpp cpu.cpp LDPC.h matrix.h
	$(CC) $(CFLAGS) accuracy.cpp cpu.cpp -o $@

check: accuracy
	./accuracy
