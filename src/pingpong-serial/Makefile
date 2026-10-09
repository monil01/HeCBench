CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

mpi-program = main-mpi
nccl-program = main-nccl

mpi-source = main-mpi.cpp
nccl-source = main-nccl.cpp

mpi-obj = $(mpi-source:.cpp=.o)
nccl-obj = $(nccl-source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(mpi-program): $(mpi-obj)
	$(CC) $(CFLAGS) $(mpi-obj) -o $@ $(LDFLAGS)

$(nccl-program): $(nccl-obj)
	$(CC) $(CFLAGS) $(nccl-obj) -o $@ $(LDFLAGS)

%.o: %.cpp pingpong_serial.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(mpi-program) $(mpi-obj)
	rm -rf $(nccl-program) $(nccl-obj)

run: $(mpi-program) $(nccl-program)
	$(LAUNCHER) ./$(mpi-program)
	$(LAUNCHER) ./$(nccl-program)
