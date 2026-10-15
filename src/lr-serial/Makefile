#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = linear_iter.cpp linear_par.cpp kernel.cpp main.cpp
obj     = linear_iter.o linear_par.o kernel.o main.o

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

$(obj): linear.h state_io.h kernel.h

accuracy: accuracy.cpp linear_iter.o linear_par.o kernel.o
	$(CC) $(CFLAGS) accuracy.cpp linear_iter.o linear_par.o kernel.o -o $@

check: accuracy
	./accuracy

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) accuracy $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 100000 0

.PHONY: clean run check
