#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp reference.cpp
obj     = main.o reference.o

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

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 8388608 100

$(obj): hwt.h Makefile

accuracy: accuracy.cpp main.cpp math_model.h hwt.h reference.cpp
	$(CC) $(CFLAGS) accuracy.cpp reference.cpp -o $@

check: accuracy
	./accuracy

.PHONY: clean run check
