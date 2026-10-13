CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
program = main
obj = main.o cc.o graph.o verify.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp cc.h graph.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run check run-smoke fetch-data
clean:
	rm -f main main.o cc.o graph.o verify.o accuracy reader_check
run: $(program)
	$(LAUNCHER) ./$(program) delaunay_n24.egr 100
fetch-data:
	curl -fL --max-time 600 -o delaunay_n24.egr https://userweb.cs.txstate.edu/~burtscher/research/ECLgraph/delaunay_n24.egr
accuracy: accuracy.cpp cc.cpp verify.cpp graph.cpp cc.h graph.h
	$(CC) $(CFLAGS) accuracy.cpp cc.cpp verify.cpp graph.cpp -o $@
reader_check: reader_check.cpp graph.cpp graph.h
	$(CC) $(CFLAGS) reader_check.cpp graph.cpp -o $@
check: accuracy
	./accuracy
smoke-only-components.egr: accuracy
	./accuracy --fixture $@
run-smoke: $(program) smoke-only-components.egr
	$(LAUNCHER) ./$(program) smoke-only-components.egr 100
