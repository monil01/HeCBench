CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
VERIFY ?= no
LAUNCHER ?=
program = main
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(VERIFY),yes)
  CFLAGS += -DVERIFY
endif

$(program): main.cpp graph.h Makefile
	$(CC) $(CFLAGS) main.cpp -o $@ $(LDFLAGS)

oracle: oracle.cpp graph.h Makefile
	$(CC) $(CFLAGS) oracle.cpp -o $@ $(LDFLAGS)

data:
	python3 prepare_data.py

run: $(program)
	$(LAUNCHER) ./$(program) graph.csv 10000 output

smoke: $(program)
	$(LAUNCHER) ./$(program) graph.csv 3 smoke-output

clean:
	rm -f main oracle main-sanitize output smoke-output

.PHONY: run smoke clean data
