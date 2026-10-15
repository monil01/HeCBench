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
main: main.o copy.o
	$(CXX) $(CXXFLAGS) $^ -o $@
accuracy: accuracy.o copy.o
	$(CXX) $(CXXFLAGS) $^ -o $@
%.o: %.cpp copy.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main 1 67108864 100
check: accuracy
	./accuracy
clean:
	rm -f main accuracy main.o copy.o accuracy.o
