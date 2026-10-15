CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = stencil_1d.cpp kernel.cpp state_io.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
LDFLAGS =

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 134217728 1000

accuracy: accuracy.cpp kernel.cpp state_io.cpp kernel.h state_io.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp state_io.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy --fixtures
