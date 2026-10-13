CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif

.PHONY: all clean run smoke check
all: main generate_dataset
main: main.cpp common.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o $@
generate_dataset: generate_dataset.cpp common.hpp
	$(CXX) $(CXXFLAGS) generate_dataset.cpp -o $@

# Same generator arguments and two input orderings as si-cuda/Makefile.
DATASET = data/out_asc_uniform_1000_1000_100.bin data/out_desc_uniform_1000_1000_100.bin
$(DATASET) &: generate_dataset
	mkdir -p data
	cd data && ../generate_dataset --iterations 100 --universe 1000 -k 1000
run: main $(DATASET)
	$(LAUNCHER) ./main --input data/out_asc_uniform_1000_1000_100.bin
	$(LAUNCHER) ./main --input data/out_desc_uniform_1000_1000_100.bin
smoke: main generate_dataset
	mkdir -p smoke-data
	cd smoke-data && ../generate_dataset --iterations 10 --universe 1000 -k 7
	$(LAUNCHER) ./main --input smoke-data/out_asc_uniform_7_1000_10.bin --partition 3 --check
check: all $(DATASET)
	python3 verify.py
clean:
	rm -f main generate_dataset
