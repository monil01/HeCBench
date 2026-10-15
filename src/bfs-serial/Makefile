#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = bfs.cpp kernel.cpp reference.cpp graph.cpp capture.cpp
obj     = bfs.o kernel.o reference.o graph.o capture.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-lto

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp bfs.h capture.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy accuracy.o

run: $(program)
	$(LAUNCHER) ./$(program) data/graph1MW_6.txt

accuracy: accuracy.o kernel.o reference.o graph.o capture.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

.PHONY: clean run
