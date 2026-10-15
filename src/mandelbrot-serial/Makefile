CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp mandel.cpp observer.cpp state_io.cpp
obj     = $(source:.cpp=.o)

CXXFLAGS := $(EXTRA_CXXFLAGS) -std=c++17 -Wall -Wextra
LDFLAGS  :=

ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
endif

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp mandel.hpp util.hpp state_io.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1000
