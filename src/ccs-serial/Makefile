CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = main.cpp kernels.cpp matrixsize.cpp readgene.cpp pair_cor.cpp bicluster_pair_score.cpp merge_bicluster.cpp print_bicluster.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
LDFLAGS =
INPUT ?= $(if $(wildcard ../ccs-cuda/Data_Constant_100_1_bicluster.txt),../ccs-cuda/Data_Constant_100_1_bicluster.txt,data/Data_Constant_100_1_bicluster.txt)
EXPECTED ?= ../ccs-cuda/ccs_constant_100_1.out
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp ccs.h
	$(CC) $(CFLAGS) -c $< -o $@
check: check.cpp source_cpu.cpp $(filter-out main.o,$(obj))
	$(CC) $(CFLAGS) -Wno-unused-result check.cpp source_cpu.cpp $(filter-out main.o,$(obj)) -o $@ $(LDFLAGS)
clean:
	rm -f $(program) $(obj) check
run: $(program)
	$(LAUNCHER) ./$(program) -t 0.9 -i $(INPUT) -o ./Output.txt -m 50 -p 1 -g 100.0 -r 100
	diff -Bb Output.txt $(EXPECTED)
.PHONY: run clean
