CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
BZ2_LIB ?= -l:libbz2.so.1.0
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Wpedantic
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
program = gerbil
all: $(program)
$(program): main.cpp
	$(CC) $(CFLAGS) $< -o $@ -lz $(BZ2_LIB)
run: $(program)
	$(LAUNCHER) ./$(program) -i -g ERR164407.fastq.gz tmp out
smoke: $(program)
	python3 tests/oracle.py --smoke ./$(program)
accuracy: $(program)
	python3 tests/oracle.py --standard ./$(program) ERR164407.fastq.gz out
dataset:
	python3 tests/fetch_dataset.py
clean:
	rm -f gerbil
.PHONY: all run smoke accuracy dataset clean
