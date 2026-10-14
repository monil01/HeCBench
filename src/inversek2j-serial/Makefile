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

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) ../inversek2j-sycl/coord_in.txt 100000

accuracy: accuracy.cpp main.cpp ../inversek2j-omp/main.cpp
	$(CC) $(CFLAGS) -Wno-unknown-pragmas accuracy.cpp -o $@

check: accuracy
	./accuracy ../inversek2j-sycl/coord_in.txt

.PHONY: clean run check
