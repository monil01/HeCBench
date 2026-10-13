CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
main: main.o solver.o
	$(CXX) $(CXXFLAGS) $^ -o $@
main.o: main.cpp solver.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
solver.o: solver.cpp solver.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
.PHONY: clean run smoke check
clean:
	rm -f main main.o solver.o accuracy smoke-main output.txt smoke-output.txt
run: main
	$(LAUNCHER) ./main output.txt
smoke:
	$(CXX) $(CXXFLAGS) -DUSE_TEST_MATRIX main.cpp solver.cpp -o smoke-main
	$(LAUNCHER) ./smoke-main smoke-output.txt
check: solver.o
	$(CXX) $(CXXFLAGS) accuracy.cpp solver.o -o accuracy
	./accuracy
