CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernel.cpp source_cpu.cpp capture.cpp
obj     = main.o kernel.o source_cpu.o capture.o

CXXFLAGS := $(EXTRA_CXXFLAGS) -std=c++17 -Wall -Wextra -fno-fast-math -ffp-contract=off -fno-lto
LDFLAGS  :=

ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
endif

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp axpby.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1000

accuracy: accuracy.cpp kernel.cpp source_cpu.cpp axpby.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernel.cpp source_cpu.cpp -o $@
