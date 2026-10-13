CXX ?= g++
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

.PHONY: all clean run verify smoke
all: main
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
verify_oracle: verify_oracle.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: main
	$(LAUNCHER) ./main msg_sp.trace.out 1
	$(LAUNCHER) ./main compression.txt
	cmp msg_sp.trace.out decompression.txt
verify: run verify_oracle
	./verify_oracle msg_sp.trace.out compression.txt 1
smoke: main
	python3 verify_smoke.py ./main
clean:
	rm -f main verify_oracle compression.txt decompression.txt
