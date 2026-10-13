CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: main
	$(LAUNCHER) ./main data/MNIST.in -r 8 -l 112 -i 10000 --seed 123 --stuck 10000
smoke: main
	$(LAUNCHER) ./main smoke.in -r 2 -l 16 -i 200 --seed 123 --stuck 10000
clean:
	rm -f main main.o
.PHONY: run smoke clean
