#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = streamcluster.cpp
obj     = streamcluster.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off -DPROFILE_TMP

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
	$(LAUNCHER) ./$(program) 10 20 256 65536 65536 1000 none output.txt 1

streamcluster.o: streamcluster.h streamcluster_cl.h kernel.h Makefile

accuracy: accuracy.cpp streamcluster.cpp streamcluster.h streamcluster_cl.h kernel.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy

.PHONY: clean run check
