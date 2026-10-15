#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = engine.cpp main.cpp regex.cpp nfautil.cpp
obj     = engine.o main.o regex.o nfautil.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../include

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp engine.h pnfa.cpp putil.cpp pnfa.h nfautil.h regex.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./runtests.sh

accuracy: accuracy.cpp engine.cpp nfautil.cpp regex.cpp source_cpu.h engine.h pnfa.cpp putil.cpp
	$(CC) $(CFLAGS) accuracy.cpp engine.cpp nfautil.cpp regex.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy
