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
main: main.cpp twell.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o $@ $(EXTRA_LDFLAGS)
accuracy: accuracy.cpp twell.hpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@ $(EXTRA_LDFLAGS)
run: main
	$(LAUNCHER) ./main --reps 100
check: accuracy
	./accuracy
clean:
	rm -f main accuracy main-sanitize accuracy-sanitize
.PHONY: run check clean
