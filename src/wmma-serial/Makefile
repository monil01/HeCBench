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
	$(LAUNCHER) ./main 0 16 16 64 100 1
	$(LAUNCHER) ./main 0 32 32 64 100 1
	$(LAUNCHER) ./main 0 256 256 256 100 1
	$(LAUNCHER) ./main 1 256 256 256 100 1
	$(LAUNCHER) ./main 0 512 512 512 100 1
	$(LAUNCHER) ./main 1 512 512 512 100 1
	$(LAUNCHER) ./main 0 1024 1024 1024 100 0
	$(LAUNCHER) ./main 1 1024 1024 1024 100 0
	$(LAUNCHER) ./main 0 4096 4096 4096 100 0
	$(LAUNCHER) ./main 1 4096 4096 4096 100 0
	$(LAUNCHER) ./main 0 8192 8192 8192 100 0
	$(LAUNCHER) ./main 1 8192 8192 8192 100 0

smoke: main
	$(LAUNCHER) ./main 0 16 16 64 3 1
	$(LAUNCHER) ./main 0 32 48 80 3 1
	$(LAUNCHER) ./main 0 256 256 256 3 1
	$(LAUNCHER) ./main 1 128 192 80 3 1

clean:
	rm -f main accuracy
.PHONY: run smoke check clean
