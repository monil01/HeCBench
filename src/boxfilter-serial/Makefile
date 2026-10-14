CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
SPATH = ../boxfilter-sycl
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -I$(SPATH) -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
objects = BoxFilter.o reference.o image.o shrUtils.o cmd_arg_reader.o
all: main
main: main.o $(objects)
	$(CC) $(CFLAGS) $^ -o $@
accuracy: accuracy.o $(objects)
	$(CC) $(CFLAGS) $^ -o $@
%.o: %.cpp boxfilter.h
	$(CC) $(CFLAGS) -c $< -o $@
shrUtils.o: $(SPATH)/shrUtils.cpp $(SPATH)/shrUtils.h
	$(CC) $(CFLAGS) -c $< -o $@
cmd_arg_reader.o: $(SPATH)/cmd_arg_reader.cpp $(SPATH)/cmd_arg_reader.h $(SPATH)/exception.h
	$(CC) $(CFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main ../boxfilter-sycl/data/lenaRGB.ppm 10000
check: accuracy
	./accuracy ../boxfilter-sycl/data/lenaRGB.ppm
clean:
	rm -f main accuracy main.o accuracy.o $(objects)
.PHONY: all run check clean
