CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source = main.cpp utils.cpp
obj = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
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

%.o: %.cpp utils.h reference.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) gisette_scale 0.0001 10 100

accuracy: accuracy.cpp main.cpp utils.cpp utils.h reference.h
	$(CC) $(CFLAGS) accuracy.cpp utils.cpp -o $@ $(LDFLAGS)

test: accuracy
	./accuracy --fixtures
