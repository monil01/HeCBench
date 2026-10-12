CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp
obj     = main.o

CXXFLAGS := $(EXTRA_CXXFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
endif

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

.PHONY: clean run
clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 8192 8192 100
