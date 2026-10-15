#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp source_cpu.cpp capture.cpp
obj     = $(source:.cpp=.o)

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

.PHONY: all run clean
all: $(program)

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp attention.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) check $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1024 32 128 1000
	$(LAUNCHER) ./$(program) 1024 64 128 1000
	$(LAUNCHER) ./$(program) 1024 128 128 1000
	$(LAUNCHER) ./$(program) 1024 256 128 1000

check: check.cpp kernel.o source_cpu.o attention.h
	$(CC) $(CFLAGS) check.cpp kernel.o source_cpu.o -o $@
