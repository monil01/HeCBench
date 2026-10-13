CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g -DDEBUG
endif

.PHONY: all clean run smoke check
all: main
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

data/input_14_1_128.bin: data_generator.py
	mkdir -p data
	python3 data_generator.py

# Standard upstream modes, sizes and repetition counts.
run: main data/input_14_1_128.bin
	$(LAUNCHER) ./main 0 100
	$(LAUNCHER) ./main 1 100
	$(LAUNCHER) ./main 2 100
	$(LAUNCHER) ./main 3 100
	$(LAUNCHER) ./main 4 100
	$(LAUNCHER) ./main 5 100

# Smoke changes only repeat count; all channel/spatial dimensions are full size.
smoke: main data/input_14_1_128.bin
	@for mode in 0 1 2 3 4 5; do $(LAUNCHER) ./main $$mode 3 || exit $$?; done
check: main data/input_14_1_128.bin
	@for mode in 0 1 2 3 4 5; do $(LAUNCHER) ./main $$mode 3 --check || exit $$?; done
clean:
	rm -f main
