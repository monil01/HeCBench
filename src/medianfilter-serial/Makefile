CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
UPATH = ../boxfilter-sycl
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -I$(UPATH) -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
objects = MedianFilter.o MedianFilterHost.o image.o shrUtils.o
all: main
main: main.o $(objects)
	$(CC) $(CFLAGS) $^ -o $@
accuracy: accuracy.o $(objects)
	$(CC) $(CFLAGS) $^ -o $@
%.o: %.cpp medianfilter.h
	$(CC) $(CFLAGS) -c $< -o $@
shrUtils.o: $(UPATH)/shrUtils.cpp $(UPATH)/shrUtils.h
	$(CC) $(CFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main ../medianfilter-sycl/data/SierrasRGB.ppm 1000
check: accuracy
	./accuracy ../medianfilter-sycl/data/SierrasRGB.ppm
clean:
	rm -f main accuracy main.o accuracy.o $(objects)
.PHONY: all run check clean
