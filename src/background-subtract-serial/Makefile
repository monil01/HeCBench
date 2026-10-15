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

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h reference.h state_io.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 4096 2048 0 102
	$(LAUNCHER) ./$(program) 4096 2048 1 102

accuracy: accuracy.cpp kernel.cpp kernel.h reference.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp -o $@

check: accuracy
	./accuracy

.PHONY: run check clean
