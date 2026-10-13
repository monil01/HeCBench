CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-fast-math
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
program = main
.PHONY: all run smoke check clean
all: $(program)
$(program): main.cpp kernels.h reference.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@
accuracy: accuracy.cpp kernels.h reference.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
run: $(program)
	$(LAUNCHER) ./$(program) 16384 16384 200
smoke: $(program)
	$(LAUNCHER) ./$(program) 128 128 3
check: accuracy
	./accuracy
clean:
	rm -f main main.o accuracy accuracy-sanitize
