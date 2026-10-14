CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off -fno-tree-vectorize
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
COMMON = main.o image.o rectangles.o stdio-wrapper.o
HEADERS = haar.h image.h stdio-wrapper.h
all: main-cpu main
main-cpu: $(COMMON) haar-cpu.o
	$(CC) $(CFLAGS) $^ -o $@
main: $(COMMON) haar-serial.o
	$(CC) $(CFLAGS) $^ -o $@
haar-cpu.o: haar.cpp $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@
haar-serial.o: haar.cpp $(HEADERS)
	$(CC) $(CFLAGS) -DSERIAL_PREPARE -c $< -o $@
%.o: %.cpp $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@
run: all
	$(LAUNCHER) ./main-cpu ../face-cuda/Face.pgm ../face-cuda/info.txt ../face-cuda/class.txt Output-cpu.pgm
	$(LAUNCHER) ./main ../face-cuda/Face.pgm ../face-cuda/info.txt ../face-cuda/class.txt Output-gpu.pgm
clean:
	rm -f main main-cpu main.o image.o rectangles.o stdio-wrapper.o haar-cpu.o haar-serial.o
.PHONY: all run clean
