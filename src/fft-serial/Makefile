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

%.o: %.cpp reference.h
	$(CC) $(CFLAGS) -c $< -o $@

accuracy: accuracy.cpp main.cpp reference.h source_inverse.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

check: accuracy
	./accuracy --fixtures

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 3 100

.PHONY: run clean check
