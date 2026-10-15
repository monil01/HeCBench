#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = Timer.cpp main.cpp OptionParser.cpp triad.cpp Option.cpp kernel.cpp
obj     = Timer.o main.o OptionParser.o triad.o Option.o kernel.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) --passes 100 -v

accuracy: accuracy.cpp kernel.cpp kernel.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp -o $@

check: accuracy
	./accuracy

.PHONY: clean run check
