CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-fast-math -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
program = main
.PHONY: all run smoke check clean
all: $(program)
$(program): main.cpp gemm.h fp8.h cli.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@
smoke_fixture: smoke_fixture.cpp gemm.h fp8.h cli.h
	$(CXX) $(CXXFLAGS) smoke_fixture.cpp -o $@
accuracy: accuracy.cpp gemm.h fp8.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
run: $(program)
	$(LAUNCHER) ./$(program) 100
smoke: smoke_fixture
	$(LAUNCHER) ./smoke_fixture 2
rank1-accuracy: rank1_accuracy.cpp gemm.h fp8.h
	$(CXX) $(CXXFLAGS) rank1_accuracy.cpp -o $@
check: accuracy rank1-accuracy
	./accuracy
	./rank1-accuracy
clean:
	rm -f main main.o smoke_fixture accuracy accuracy-sanitize rank1-accuracy
