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
.PHONY: run smoke check clean
$(program): main.cpp format.h verify.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@
accuracy: accuracy.cpp format.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
run: $(program)
	$(LAUNCHER) ./$(program) 536870912 100
smoke: $(program)
	$(LAUNCHER) ./$(program) 65536 3
check: accuracy
	./accuracy
clean:
	rm -f main accuracy main.o
