CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
POINTS = 97178
DATAPARS = -d ./data/small/Datapnts.1 -p $(POINTS)
RANDPARS = -r ./data/small/Randompnts -n 100 -q $(POINTS)
ANALPARS = -b 5 -l 1 -u 10000 -a -j 10
OUTFILE = ./small_results_test.dat
program = main
source = main.cpp args.cpp compute.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp args.h kernel.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj) $(OUTFILE)
run: $(program)
	$(LAUNCHER) ./$(program) $(DATAPARS) $(RANDPARS) $(ANALPARS) -o $(OUTFILE)
