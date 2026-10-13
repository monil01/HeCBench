CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
# Native instruction selection is optional; no intrinsics or threading runtime.
HOST_FLAGS ?= -march=native
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off $(HOST_FLAGS)
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif

main: main.o
	$(CXX) $(CXXFLAGS) $< -o $@
main.o: main.cpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
.PHONY: clean run smoke check
clean:
	rm -f main main.o accuracy
run: main
	$(LAUNCHER) ./main 1
	$(LAUNCHER) ./main 2
	$(LAUNCHER) ./main 3
	$(LAUNCHER) ./main 4
smoke: main
	$(LAUNCHER) ./main 1 2 3 33 19 2
	$(LAUNCHER) ./main 2 2 3 33 19 2
	$(LAUNCHER) ./main 3 2 3 33 19 2
	$(LAUNCHER) ./main 4 2 3 33 19 2
check:
	$(CXX) $(CXXFLAGS) accuracy.cpp -o accuracy
	./accuracy
