CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
program = main
source  = main.cpp
obj     = main.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../thomas-cuda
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
%.o: %.cpp ../thomas-cuda/ThomasMatrix.hpp ../thomas-cuda/utils.hpp
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf $(program) $(obj)
run: $(program)
	$(LAUNCHER) ./$(program) 128 256 64 1
