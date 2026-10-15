#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = options.cpp main.cpp score_kernels.cpp
obj     = options.o main.o score_kernels.o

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

%.o: %.cpp options.h scoped_ptrs.h score_kernels.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

check_state: check_state.cpp source_cpu.h
	$(CC) $(CFLAGS) check_state.cpp -o $@ $(LDFLAGS)

accuracy: accuracy.cpp score_kernels.cpp score_kernels.h source_cpu.h
	$(CC) $(CFLAGS) -DSCORE_DIAGNOSTIC accuracy.cpp score_kernels.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy

clean:
	$(RM) $(program) $(obj) accuracy check_state

run: $(program)
	$(LAUNCHER) ./$(program) -p=1000
.PHONY: clean check run
