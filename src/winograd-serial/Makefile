#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
INPUT_SIZE = 1024

program = main
source  = main.cpp utils.cpp
obj     = main.o utils.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -DMAP_SIZE=$(INPUT_SIZE) -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off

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

$(obj): utils.h Makefile
accuracy: accuracy.cpp main.cpp utils.cpp utils.h
	$(CC) $(CFLAGS) accuracy.cpp utils.cpp -o $@
check: accuracy
	./accuracy
