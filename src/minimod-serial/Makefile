CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g -DDEBUG
endif
SOURCES = main.cpp constants.cpp grid.cpp pml.cpp data_setup.cpp minimig.cpp
main: $(SOURCES) constants.h grid.h pml.h data_setup.h
	$(CXX) $(CXXFLAGS) $(SOURCES) -o $@
run: main
	$(LAUNCHER) ./main --warm-up --niters 1 --grid 256 --nsteps 1000
smoke: main
	$(LAUNCHER) ./main --grid 56 --nsteps 4
accuracy: accuracy.cpp constants.cpp grid.cpp pml.cpp data_setup.cpp minimig.cpp
	$(CXX) $(CXXFLAGS) accuracy.cpp constants.cpp grid.cpp pml.cpp data_setup.cpp minimig.cpp -o $@
check: accuracy
	./accuracy
clean:
	rm -f main accuracy *.o
.PHONY: run smoke clean check
