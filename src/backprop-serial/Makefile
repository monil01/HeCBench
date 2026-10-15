#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
DUMP      = no
LAUNCHER  =

program = main
source  = backprop.cpp facetrain.cpp imagenet.cpp main.cpp kernels.cpp state_io.cpp training.cpp
obj     = backprop.o facetrain.o imagenet.o main.o kernels.o state_io.o training.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off

ifeq ($(DUMP),yes)
  CFLAGS += -DOUTPUT
endif

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp backprop.h kernels.h reference.h state_io.h training.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy check_state

run: $(program)
	$(LAUNCHER) ./$(program) 65536

accuracy: accuracy.cpp backprop.cpp kernels.cpp training.cpp validation_state.h validation_checks.h math_oracle.h source_cpu.h
	$(CC) $(CFLAGS) accuracy.cpp backprop.cpp kernels.cpp training.cpp -o $@ $(LDFLAGS)

check_state: check_state.cpp validation_state.h validation_checks.h math_oracle.h source_cpu.h
	$(CC) $(CFLAGS) check_state.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy
