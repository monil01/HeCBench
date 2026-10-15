#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp wallace_kernel.cpp
obj     = main.o wallace_kernel.o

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

%.o: %.cpp constants.h wallace_kernel.h rand_helpers.h reference.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) accuracy check_state $(obj)

accuracy: accuracy.cpp wallace_kernel.o constants.h rand_helpers.h reference.h
	$(CC) $(CFLAGS) accuracy.cpp wallace_kernel.o -o $@

run: $(program)
	$(LAUNCHER) ./$(program) 1000

.PHONY: clean run
