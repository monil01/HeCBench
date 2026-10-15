#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp search_kernels.cpp
obj     = main.o search_kernels.o

CPPFLAGS += -DSS_INPUT_DIR='"$(abspath data)"'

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
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program) data
	$(LAUNCHER) ./$(program) ../ss-sycl/StringSearch_Input.txt clEnqueueNDRangeKernel 20000

$(obj): StringSearch.h search_kernels.h Makefile

data:
	python3 fetch_data.py

.PHONY: clean run data
