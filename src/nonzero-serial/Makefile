CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp
obj     = main.o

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

%.o: %.cpp capture.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

accuracy: accuracy.cpp main.cpp capture.h
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

check: accuracy
	./accuracy --fixtures

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 2048 2048 100

.PHONY: clean check run
