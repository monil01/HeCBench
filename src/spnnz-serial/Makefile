#===============================================================================
# Serial Makefile derived from spnnz-cuda.
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
LDFLAGS =

.PHONY: all clean run

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

all: $(program)

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp utils.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 20082 20082 150616 1000
	$(LAUNCHER) ./$(program) 41490 41490 17590850 1000

accuracy: accuracy.cpp main.cpp utils.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@ $(LDFLAGS)

test: accuracy
	./accuracy --fixtures
