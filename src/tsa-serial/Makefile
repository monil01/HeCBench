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

%.o: %.cpp kernels.h reference.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy check_state

run: $(program)
	$(LAUNCHER) ./$(program) 1024 1024 100

accuracy: accuracy.cpp main.cpp kernels.h reference.h state_io.h source_cpu.h math_oracle.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy

check_state: check_state.cpp source_cpu.h math_oracle.h
	$(CC) $(CFLAGS) check_state.cpp -o $@ $(LDFLAGS)
