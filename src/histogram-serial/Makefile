#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = histogram_compare_base.cpp serial_state.cpp
obj     = $(source:.cpp=.o)

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Wno-misleading-indentation -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp histogram_gmem_atomics.hpp histogram_smem_atomics.hpp mersenne.h test_util.hpp serial_state.hpp Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) --i=100

check: check.cpp source_cpu.cpp serial_state.cpp histogram_compare_base.cpp histogram_gmem_atomics.hpp histogram_smem_atomics.hpp serial_state.hpp
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections check.cpp source_cpu.cpp serial_state.cpp -Wl,--gc-sections -o $@

.PHONY: run clean
