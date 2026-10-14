CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
main: main.cpp engine.h interpolation.inc options.h cxxopts.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o $@
accuracy: accuracy.cpp engine.h interpolation.inc options.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
run: main
	$(LAUNCHER) ./main
clean:
	rm -f main accuracy main-sanitize accuracy-sanitize tsne_mnist_output.txt dump_ys.txt
