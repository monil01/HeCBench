CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g -DDEBUG
endif
main: main.cpp solver.cpp solver.h reference.h
	$(CXX) $(CXXFLAGS) main.cpp solver.cpp -o $@
accuracy: accuracy.cpp solver.cpp solver.h reference.h
	$(CXX) $(CXXFLAGS) accuracy.cpp solver.cpp -o $@
run: main
	$(LAUNCHER) ./main 100
smoke: main
	$(LAUNCHER) ./main 1 --smoke
check: accuracy
	./accuracy
clean:
	rm -f main accuracy
.PHONY: run smoke check clean
