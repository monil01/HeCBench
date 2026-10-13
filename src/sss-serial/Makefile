CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
GSL ?= /usr
LAUNCHER ?=

program = main
source = main.cpp
helpers = graph.cpp graph.h gwish.cpp utilities.cpp DPmixGGM.cpp DPmixGGM_Lists.cpp DPmixGGM_SSSmoves.cpp
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -I$(GSL)/include
LDFLAGS = -L$(GSL)/lib -L$(GSL)/lib/x86_64-linux-gnu -Wl,--disable-new-dtags -Wl,-rpath,$(GSL)/lib -Wl,-rpath,$(GSL)/lib/x86_64-linux-gnu -lgsl -lgslcblas -lm
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): main.o
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)
main.o: $(source) $(helpers) Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f main main.o accuracy main-sanitize accuracy-sanitize RES/f9_n150_p50_modes_CPU.txt
run: $(program)
	mkdir -p RES
	$(LAUNCHER) GSL_RNG_SEED=123 ./$(program) f9_n150_p50
accuracy: accuracy.cpp $(helpers) main.cpp
	$(CC) $(CFLAGS) accuracy.cpp -o $@ $(LDFLAGS)
check: accuracy
	./accuracy
main-sanitize: $(source) $(helpers)
	$(CC) $(CFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(source) -o $@ $(LDFLAGS)
accuracy-sanitize: accuracy.cpp main.cpp $(helpers)
	$(CC) $(CFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer accuracy.cpp -o $@ $(LDFLAGS)
smoke: main-sanitize
	GSL_RNG_SEED=123 ASAN_OPTIONS=detect_leaks=1 ./main-sanitize smoke_subset
.PHONY: clean run check
