#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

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

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy fullcheck accuracy.o fullcheck.o

run: $(program)
	$(LAUNCHER) ./$(program) 10000

# Included implementation fragments require the parent translation unit.
main.o: $(wildcard *.h *.cpp) Makefile

accuracy: accuracy.o
	$(CC) $(CFLAGS) $^ -o $@
fullcheck: fullcheck.o
	$(CC) $(CFLAGS) $^ -o $@
accuracy.o: accuracy.cpp kernels.cpp util.h
fullcheck.o: fullcheck.cpp
check: accuracy
	./accuracy
