#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = param.c base.c main.c util.c prna.cpp
obj     = param.o base.o main.o util.o prna.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -DFLOAT -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp base.h cu.h prna.h param.h real.h util.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c base.h cu.h prna.h param.h real.h util.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) ../prna-cuda/HIV1-NL43.seq

.PHONY: clean run
