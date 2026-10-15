CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source = main.cpp kernel.cpp
obj = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../romberg-cuda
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

%.o: %.cpp ../romberg-cuda/reference.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 128 64 1000

accuracy: accuracy.cpp kernel.cpp kernel.h ../romberg-cuda/reference.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy --fixtures
