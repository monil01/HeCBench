#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
INPUT ?= ../tqs-cuda/input/patternsNP100NB512FB25.txt

program = main
source  = host_task.cpp main.cpp kernel.cpp
obj     = host_task.o main.o kernel.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h config.h support/task.h support/verify.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) -f $(INPUT)

accuracy: accuracy.cpp kernel.cpp host_task.cpp source_cpu.h config.h kernel.h support/task.h support/verify.h Makefile
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp host_task.cpp -o $@

check: accuracy
	./accuracy

.PHONY: clean run check
