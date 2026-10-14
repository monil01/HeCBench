#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = utils.cpp main.cpp reference.cpp
obj     = utils.o main.o reference.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall 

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
	$(LAUNCHER) ./$(program) 100 100000

# Included implementation fragments require the parent translation unit.
main.o: $(wildcard *.h *.cpp) Makefile

accuracy: accuracy.cpp kernels.cpp utils.cpp reference.cpp utils.h
	$(CC) $(CFLAGS) accuracy.cpp utils.cpp reference.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy

.PHONY: run clean check
