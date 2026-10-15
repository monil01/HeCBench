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

%.o: %.cpp state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy control.o

run: $(program)
	$(LAUNCHER) ./$(program) 4096 4096 1000

control.o: main.cpp state_io.h heat2d.h
	$(CC) $(CFLAGS) -DHEAT2D_NO_MAIN -c main.cpp -o $@

accuracy: accuracy.cpp control.o heat2d.h
	$(CC) $(CFLAGS) accuracy.cpp control.o -o $@

.PHONY: clean run
