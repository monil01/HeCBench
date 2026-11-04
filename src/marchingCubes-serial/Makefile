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
program = main
all: $(program)
main: main.cpp tables.h count_reference.h Makefile
	$(CXX) $(CXXFLAGS) main.cpp -o $@
verify: verify.cpp main.cpp tables.h count_reference.h Makefile
	$(CXX) $(CXXFLAGS) verify.cpp -o $@
run: main
	$(LAUNCHER) ./$(program) 100
smoke: main
	$(LAUNCHER) ./$(program) 1
check: verify
	$(LAUNCHER) ./verify
clean:
	rm -f main verify
.PHONY: all run smoke check clean
