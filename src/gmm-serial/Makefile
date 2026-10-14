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

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

RUN_DIR ?= ../../.porting-state/porting_logs/gmm-serial
run: $(program)
	mkdir -p "$(RUN_DIR)"
	cd "$(RUN_DIR)" && $(LAUNCHER) "$(abspath $(program))" 500 "$(abspath data)" result

accuracy: accuracy.cpp gaussian_kernel.cpp cluster.cpp gaussian.h verification.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy

# Included implementation fragments require the parent translation unit.
main.o: $(wildcard *.h *.cpp) Makefile
