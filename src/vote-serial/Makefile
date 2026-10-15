CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernels.cpp
obj     = main.o kernels.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-lto

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS := -fno-lto

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h reference.h evidence.h Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 10000000

accuracy: accuracy.cpp main.cpp kernels.o kernels.h reference.h evidence.h
	$(CXX) $(CFLAGS) accuracy.cpp kernels.o -o $@ $(LDFLAGS)
