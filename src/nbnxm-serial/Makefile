CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
HOST_FLAGS ?= -march=native
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off $(HOST_FLAGS)
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g -DDEBUG
endif
main: main.o kernel.o
	$(CXX) $(CXXFLAGS) $^ -o $@
main.o: main.cpp kernel.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
kernel.o: kernel.cpp kernel.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
.PHONY: clean run contract smoke check
clean:
	rm -f main main.o kernel.o accuracy
run: main
	$(LAUNCHER) ./main 10000
contract: main
	$(LAUNCHER) ./main 100
smoke: main
	$(LAUNCHER) ./main 1
check: kernel.o
	$(CXX) $(CXXFLAGS) accuracy.cpp kernel.o -o accuracy
	./accuracy
