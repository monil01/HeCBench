#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp distance.cpp distance_kernel.cpp
obj     = $(source:.cpp=.o)

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off -I.

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp distance.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) check

run: $(program)
	$(LAUNCHER) ./$(program) data/locations.txt 100

check: check.cpp source_cpu.cpp ../haversine-omp/distance.cpp distance.o distance_kernel.o
	$(CC) $(CFLAGS) -Wno-unknown-pragmas check.cpp source_cpu.cpp distance.o distance_kernel.o -o $@ $(LDFLAGS)
.PHONY: clean run
