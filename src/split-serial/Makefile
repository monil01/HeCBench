#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp
obj     = main.o kernel.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../include -fno-lto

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
	$(LAUNCHER) ./$(program) 33554432 1000

# Included implementation fragments require the parent translation unit.
main.o kernel.o: $(wildcard *.h *.cpp) Makefile

accuracy: accuracy.cpp main.cpp verify.cpp kernel.cpp source_cpu.cpp split.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp source_cpu.cpp -o $@

check: accuracy
	./accuracy

.PHONY: run clean check
