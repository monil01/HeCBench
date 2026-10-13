CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
$(program): main.cpp
	$(CC) $(CFLAGS) $< -o $@
clean:
	rm -f main main.o
output.tns: generate_tensor.py
	python3 generate_tensor.py output.tns 2%4096 2%4096 2%4096 2%512
test: toy.tns $(program)
	$(LAUNCHER) ./$(program) -i toy.tns -m 0 -R 32 -f 128 -w 1
run: output.tns $(program)
	$(LAUNCHER) ./$(program) -i output.tns -m 0 -R 32 -f 128 -w 4
.PHONY: clean run test
