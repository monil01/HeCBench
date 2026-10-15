CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernel.cpp reference.cpp capture.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-lto

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS :=

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h reference.h capture.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) accuracy $(obj)

accuracy: accuracy.cpp kernel.cpp reference.cpp kernel.h reference.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp reference.cpp -o $@ $(LDFLAGS)

run: $(program)
	$(LAUNCHER) ./$(program) 8640 15360 1000
