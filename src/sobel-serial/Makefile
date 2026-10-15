#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
# kernels.cpp is included only by filter.cpp; no duplicate object.
source  = reference.cpp main.cpp filter.cpp
obj     = reference.o main.o filter.o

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

%.o: %.cpp sobel.h bitmap_guard.h state_io.h kernels.cpp Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) ../sobel-sycl/SobelFilter_Input.bmp 100000

accuracy: accuracy.cpp filter.cpp reference.cpp sobel.h kernels.cpp
	$(CC) $(CFLAGS) accuracy.cpp filter.cpp reference.cpp -o $@

check: accuracy
	./accuracy

.PHONY: clean run check
