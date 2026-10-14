#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
BLOCK_SIZE = 256

program = main
source  = main.cpp
obj     = main.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -DBLOCK_SIZE=$(BLOCK_SIZE) -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off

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
	$(LAUNCHER) ./$(program) -x 128 -y 128 -z 10 -np 400000

main.o: kernels.h Makefile
accuracy: accuracy.cpp main.cpp kernels.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@
check: accuracy
	./accuracy
