CXX ?= g++
LAUNCHER ?=
OPTIMIZE ?= yes
DEBUG ?= no
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-lto -fno-tree-vectorize -fno-tree-slp-vectorize
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
.PHONY: all run check clean
all: main accuracy
main: main.o kernels.o warp.o
	$(CXX) $(CXXFLAGS) $^ -o $@
accuracy: accuracy.o kernels.o warp.o source_control.o
	$(CXX) $(CXXFLAGS) $^ -o $@
source_control.o: CXXFLAGS += -fwrapv
%.o: %.cpp aggregate.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main 1000
check: accuracy
	./accuracy
clean:
	rm -f main accuracy main.o kernels.o warp.o accuracy.o source_control.o
