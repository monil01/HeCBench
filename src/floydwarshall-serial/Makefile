CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernels.cpp
obj     = main.o kernels.o

CXXFLAGS := $(EXTRA_CXXFLAGS) -std=c++17 -Wall -Wextra -fno-lto
LDFLAGS  := -fno-lto

ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
endif

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h reference.h evidence.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1024 100 16

accuracy: accuracy.cpp kernels.o kernels.h reference.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernels.o -o $@ $(LDFLAGS)
