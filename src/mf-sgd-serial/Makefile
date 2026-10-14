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

.PHONY: all clean run smoke
all: main
main: main.cpp half.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@
clean:
	rm -f main main-sanitize
# Exact upstream data/netflix/run.sh arguments. 750 rounds up to 752 workers.
run: main
	$(LAUNCHER) ./main -g 1 -l 0.05 -a 0.08 -b 0.3 -u 1 -v 1 -x 1 -y 1 -s 750 -k 128 -t 20 data/netflix/netflix_train.bin
smoke: main
	python3 check.py ./main
