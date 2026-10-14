#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
RUN_DIR ?= $(abspath ../../.porting-state/porting_logs/tridiagonal-serial)

program = main
source  = main.cpp shrUtils.cpp cmd_arg_reader.cpp
obj     = main.o shrUtils.o cmd_arg_reader.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../include -DBENCH_ITERATIONS=100 -DUNIX
CFLAGS += -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

all: $(program)

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	mkdir -p "$(RUN_DIR)"
	cd "$(RUN_DIR)" && $(LAUNCHER) "$(abspath $(program))" -num_systems=524288
	cd "$(RUN_DIR)" && $(LAUNCHER) "$(abspath $(program))" --lmem -num_systems=524288
	cd "$(RUN_DIR)" && $(LAUNCHER) "$(abspath $(program))" --vec4 -num_systems=524288

main.o: main.cpp tridiagonal.h cpu_solvers.h test_gen_result_check.h pcr_small_systems.h cyclic_small_systems.h sweep_small_systems.h pcr_kernels.cpp cyclic_kernels.cpp sweep_kernels.cpp

accuracy: accuracy.cpp main.cpp pcr_kernels.cpp cyclic_kernels.cpp sweep_kernels.cpp sweep_small_systems.h cpu_solvers.h test_gen_result_check.h shrUtils.o cmd_arg_reader.o
	$(CC) $(CFLAGS) accuracy.cpp shrUtils.o cmd_arg_reader.o -o $@

check: accuracy
	cd $(RUN_DIR) && $(abspath accuracy)

.PHONY: all clean run check
