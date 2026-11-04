CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp
obj     = main.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CXX) $(CFLAGS) $(obj) -o $@

%.o: %.cpp
	$(CXX) $(CFLAGS) -c $< -o $@

main.o: philox.hpp

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1048576 10
