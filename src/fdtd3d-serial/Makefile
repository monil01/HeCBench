#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = FDTD3dGPU.cpp cmd_arg_reader.cpp shrUtils.cpp FDTD3dReference.cpp main.cpp
obj     = FDTD3dGPU.o cmd_arg_reader.o shrUtils.o FDTD3dReference.o main.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../include

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) --dimx=192 --dimy=184 --timesteps=90
