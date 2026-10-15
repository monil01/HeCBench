#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp math.cpp
obj     = main.o kernel.o math.o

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

%.o: %.cpp kernel.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) accuracy source-main $(obj) source_cpu.o

run: $(program)
	$(LAUNCHER) ./$(program) 100

accuracy: accuracy.cpp kernel.o math.o source_cpu.o source_cpu.h kernel.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.o math.o source_cpu.o -o $@

source-main: main.cpp source_cpu.o source_cpu.h kernel.h state_io.h
	$(CC) $(CFLAGS) -DLDA_SOURCE_CONTROL main.cpp source_cpu.o -o $@

.PHONY: clean run
