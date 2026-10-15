CXX ?= g++
LAUNCHER ?=
MAX_GPU ?= 8
OPTIMIZE ?= yes
DEBUG ?= no
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -DMAX_GPU_COUNT=$(MAX_GPU) -ffp-contract=off -fno-lto -fno-tree-vectorize -fno-tree-slp-vectorize
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
.PHONY: all run check clean
all: main accuracy
main: main.o kernel.o
	$(CXX) $(CXXFLAGS) $^ -o $@
accuracy: accuracy.o kernel.o source_cpu.o
	$(CXX) $(CXXFLAGS) $^ -o $@
%.o: %.cpp functions.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main 1000
check: accuracy
	./accuracy
clean:
	rm -f main accuracy main.o kernel.o source_cpu.o accuracy.o
