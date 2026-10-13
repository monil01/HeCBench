CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = main.cpp gate/*.cpp parser/*.cpp sim/*.cpp util/*.cpp wave/*.cpp
header = gate/*.h parser/*.h sim/*.h util/*.h wave/*.h
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Igate -Iparser -Isim -Iutil -Iwave
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): $(source) $(header) Makefile
	$(CC) $(CFLAGS) $(source) -o $@ $(LDFLAGS)
clean:
	rm -f $(program) check_accuracy main-sanitize *.saif
check_accuracy: check_accuracy.cpp
	$(CC) $(EXTRA_CFLAGS) -std=c++17 -O2 -Wall $< -o $@
run: $(program)
	$(LAUNCHER) ./$(program) ../logic-resim-cuda/Simulation/toy/intermediate.file \
	../logic-resim-cuda/Simulation/toy/NV_NVDLA_partition_o_dc_24x33x55_5x5x55x25_int8_input.vcd \
	0 2972036001 toy-result.saif
