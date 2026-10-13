CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
accuracy: accuracy.cpp main.cpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
check: accuracy
	./accuracy
run: main
	$(LAUNCHER) ./main 8 32 128 4096 128 100
	$(LAUNCHER) ./main 8 32 128 4096 1024 100
	$(LAUNCHER) ./main 8 32 128 4096 8192 100
	$(LAUNCHER) ./main 8 32 128 4096 131072 100
smoke: main
	$(LAUNCHER) ./main 2 3 32 65 7 2
	$(LAUNCHER) ./main 1 2 120 33 5 2
clean:
	rm -f main accuracy accuracy-sanitize
.PHONY: check run smoke clean
