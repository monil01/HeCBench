CXX = g++
CC = gcc
OPTIMIZE = yes
DEBUG = no
VERIFY = yes
LAUNCHER =
V = data/nicslu/source
INC = -I. -iquote$(V) -iquotedata/nicslu/util
FLAGS = -Wall -fno-tree-vectorize -fno-tree-slp-vectorize $(INC)
ifeq ($(OPTIMIZE),yes)
 FLAGS += -O3
endif
ifeq ($(DEBUG),yes)
 FLAGS += -g -DDEBUG
endif
ifeq ($(VERIFY),yes)
 FLAGS += -DVERIFY
endif
CXXFLAGS = $(EXTRA_CFLAGS) -std=c++17 $(FLAGS)
CFLAGS = $(EXTRA_CFLAGS) -std=gnu99 $(FLAGS)
VENDOR = nicslu_initialize nicslu_destroy nicslu_matrix nicslu_internal nicslu_global nicslu_check nicslu_analyze nicslu_mc64 nicslu_amd nicslu_mc64scale nicslu_scale nicslu_sort system timer_c
VOBJ = $(addprefix build-local/,$(addsuffix .o,$(VENDOR)))
OBJ = main.o numeric.o symbolic.o preprocess.o Timer.o vendor_cleanup.o build-local/nicslu_readfile.o $(VOBJ)
main: $(OBJ)
	$(CXX) $(CXXFLAGS) $^ -lm -o $@
data/.prepared: prepare.py ../slu-cuda/src/nicslu.tar.bz2
	python3 prepare.py
	touch $@
$(OBJ): | data/.prepared
$(addprefix $(V)/,$(addsuffix .c,$(VENDOR))) data/nicslu/util/nicslu_readfile.c: data/.prepared
	@test -f $@
%.o: %.cpp type.h symbolic.h numeric.h Timer.h preprocess.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
vendor_cleanup.o: vendor_cleanup.c
	$(CC) $(CFLAGS) -c $< -o $@
build-local/%.o: $(V)/%.c
	mkdir -p build-local
	$(CC) $(CFLAGS) -c $< -o $@
build-local/nicslu_readfile.o: data/nicslu/util/nicslu_readfile.c
	mkdir -p build-local
	$(CC) $(CFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main -i data/nicslu/demo/ASIC_100k.mtx
test: main
	$(LAUNCHER) ./main -i data/nicslu/test/add32.mtx
clean:
	rm -f main $(OBJ)
.PHONY: run test clean
