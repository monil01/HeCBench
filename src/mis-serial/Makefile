CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
program = main
source  = main.cpp
obj     = main.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../mis-cuda
LDFLAGS =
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
%.o: %.cpp ../mis-cuda/graph.h
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf $(program) $(obj)
run: $(program)
	$(LAUNCHER) ./$(program) ../mis-cuda/internet.egr 1
