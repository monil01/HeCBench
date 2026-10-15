CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp fft.cpp reference.cpp observe.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off -fno-lto

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS := -lm

$(program): $(obj)
	$(CXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp fft.h reference.h
	$(CXX) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1024 1000
