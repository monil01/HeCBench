#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = g++
OPTIMIZE  = yes
DEBUG     = no
DEVICE    = gpu
LAUNCHER  =

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cpp

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../include -ffp-contract=off

# Linker Flags
LDFLAGS = 

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS  += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.cpp urng.h bitmap_guard.h Makefile ../include/SDKBitMap.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) ../urng-sycl/URNG_Input.bmp 1000

accuracy: accuracy.cpp main.cpp kernel.cpp urng.h bitmap_guard.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy ../urng-sycl/URNG_Input.bmp

.PHONY: run clean check
