CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source = main.cpp kernel.cpp functions.cpp reference.cpp capture.cpp
obj = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-lto
LDFLAGS =

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

all: $(program)

%.o: %.cpp kernel.h functions.h reference.h capture.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) accuracy $(obj)

accuracy: accuracy.cpp kernel.cpp functions.cpp reference.cpp kernel.h functions.h reference.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp functions.cpp reference.cpp -o $@ $(LDFLAGS)

run: $(program)
	$(LAUNCHER) ./$(program) 2048 50176 100
