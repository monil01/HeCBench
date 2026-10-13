CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS = -std=c++17 -Wall -Wextra -ffp-contract=off $(EXTRA_CFLAGS)
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
.PHONY: all run smoke check clean
all: main
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: main
	$(LAUNCHER) ./main
smoke: main
	$(LAUNCHER) ./main --smoke
check: main
	python3 oracle.py
clean:
	rm -f main
