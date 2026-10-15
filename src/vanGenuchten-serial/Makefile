CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source = main.cpp kernel.cpp state_io.cpp
obj = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../vanGenuchten-cuda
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

%.o: %.cpp ../vanGenuchten-cuda/reference.h kernel.h constants.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 256 256 256 1000

accuracy: accuracy.cpp kernel.cpp state_io.cpp kernel.h constants.h state_io.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp state_io.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy --fixtures
