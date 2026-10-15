CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernel.cpp
obj     = main.o kernel.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS :=

$(program): $(obj)
	$(CXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h reference.h Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program)

.PHONY: run clean
