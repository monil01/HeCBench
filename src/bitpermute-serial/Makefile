CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp
obj     = main.o

CXXFLAGS := $(EXTRA_CXXFLAGS) -std=c++17 -Wall

ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
endif

LDFLAGS :=

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1
