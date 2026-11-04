#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = frna.cpp main.c util.c fparam.c fbase.c
obj     = frna.o main.o util.o fparam.o fbase.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -DINT -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off
CFLAGS += -DFRNA_DATA_DIR='"$(abspath .data)"'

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

accuracy: accuracy.cpp source_cpu.cpp frna.cpp util.c fparam.c fbase.c
	$(CC) $(CFLAGS) accuracy.cpp source_cpu.cpp util.c fparam.c fbase.c -o $@ -lm

check: accuracy
	./accuracy .data/data_tables

data:
	bash recover_data.sh

.PHONY: clean run check data

run: $(program)
	$(LAUNCHER) ./$(program) ../prna-cuda/HIV1-NL43.seq  hiv1-nl43.out
