#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp reference.cpp state_io.cpp
obj     = main.o kernel.o reference.o state_io.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-lto

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp geometry.h kernel.h reference.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy accuracy.o

run: $(program)
	$(LAUNCHER) ./$(program) data/CT-MONO2-16-brain.raw result.raw 1000000

accuracy: accuracy.o kernel.o reference.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

.PHONY: clean run
