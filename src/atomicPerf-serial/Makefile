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

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../atomicPerf-cuda

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp ../atomicPerf-cuda/reference.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

accuracy: accuracy.cpp main.cpp source_cpu.h ../atomicPerf-cuda/reference.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy

check_state: check_state.cpp
	$(CC) $(CFLAGS) check_state.cpp -o $@ $(LDFLAGS)

clean:
	$(RM) $(program) $(obj) accuracy check_state

run: $(program)
	$(LAUNCHER) ./$(program) 1024

.PHONY: clean check run
