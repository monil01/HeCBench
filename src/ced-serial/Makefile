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
all: main
main: main.cpp pipeline.h Makefile
	$(CXX) $(CXXFLAGS) main.cpp -o $@
verify: verify.cpp reference_cpu.cpp reference_cpu.h pipeline.h main.cpp Makefile
	$(CXX) $(CXXFLAGS) verify.cpp reference_cpu.cpp -o $@
run: main
	$(LAUNCHER) ./main -a 0
smoke: main
	$(LAUNCHER) ./main -a 0 -w 0 -r 1
check: verify
	$(LAUNCHER) ./verify
fixtures: verify
	$(LAUNCHER) ./verify --fixtures
clean:
	rm -f main verify verify-sanitize
.PHONY: all run smoke check fixtures clean
