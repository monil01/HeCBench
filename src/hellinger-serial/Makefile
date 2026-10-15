CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=
VERIFY    ?= yes
FP64      ?= no

program = main
precision = fp32
ifeq ($(FP64),yes)
  program = main-fp64
  precision = fp64
endif
ifeq ($(VERIFY),no)
  program := $(program)-noverify
endif
source = main.cpp kernels.cpp verification.cpp
obj = $(patsubst %.cpp,%.$(precision).$(VERIFY).o,$(source))

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto
LDFLAGS := -lm -fno-lto
ifeq ($(FP64),yes)
  CFLAGS += -DDOUBLE_PRECISION
endif
ifeq ($(VERIFY),yes)
  CFLAGS += -DVERIFY
endif

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.$(precision).$(VERIFY).o: %.cpp types.h verify.h capture.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 100

.PHONY: clean run check
check:
	python3 check/gates.py
