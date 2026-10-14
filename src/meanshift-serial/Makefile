CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp
obj     = main.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off
LDFLAGS :=

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

all: $(program)

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp constants.h utils.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) ../meanshift-cuda/dataset/data.csv ../meanshift-cuda/dataset/centroids.csv

accuracy: accuracy.cpp main.cpp utils.h constants.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy ../meanshift-cuda/dataset/data.csv

.PHONY: run clean check
