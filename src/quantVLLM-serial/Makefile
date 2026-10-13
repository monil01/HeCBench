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
CXXFLAGS += -g
endif
main: main.o quant.o
	$(CXX) $(CXXFLAGS) $^ -o $@
main.o: main.cpp quant.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
quant.o: quant.cpp quant.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
.PHONY: clean run smoke check
clean:
	rm -f main main.o quant.o accuracy
run: main
	$(LAUNCHER) ./main 4096 5137 1000
smoke: main
	$(LAUNCHER) ./main 3 33 2
check: quant.o
	$(CXX) $(CXXFLAGS) accuracy.cpp quant.o -o accuracy
	./accuracy
