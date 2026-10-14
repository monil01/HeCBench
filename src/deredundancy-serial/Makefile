#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = utils.cpp main.cpp
obj     = utils.o main.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off -DOMP_REDUCE

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp utils.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) i ../deredundancy-sycl/testData.fasta

# Included implementation fragments require the parent translation unit.
main.o: $(wildcard *.h *.cpp) Makefile
