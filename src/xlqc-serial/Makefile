CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
GSL_PREFIX ?=
ifeq ($(strip $(GSL_PREFIX)),)
GSL_CFLAGS ?= $(shell pkg-config --cflags gsl 2>/dev/null)
GSL_LIBS ?= $(shell pkg-config --libs gsl 2>/dev/null || echo -lgsl -lgslcblas)
else
GSL_INCLUDE_DIR ?= $(GSL_PREFIX)/include
GSL_LIBRARY_DIR ?= $(firstword $(wildcard $(GSL_PREFIX)/lib/$(shell $(CXX) -dumpmachine) $(GSL_PREFIX)/lib64 $(GSL_PREFIX)/lib))
GSL_CFLAGS ?= -I$(GSL_INCLUDE_DIR)
GSL_LIBS ?= -L$(GSL_LIBRARY_DIR) -Wl,-rpath,$(GSL_LIBRARY_DIR) -lgsl -lgslcblas
endif
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I. -Iint_lib $(GSL_CFLAGS)
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
SOURCES = main.cpp basis.cc scf.cc int_lib/crys.cc int_lib/cints.cc
OBJECTS = main.o basis.o scf.o int_lib/crys.o int_lib/cints.o
HEADERS = typedef.h basis.h scf.h rys.h int_lib/crys.h int_lib/cints.h
main: $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $@ $(GSL_LIBS)
main.o: main.cpp cuda_rys_sp.cpp cuda_rys_dp.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c main.cpp -o $@
%.o: %.cc $(HEADERS)
	$(CXX) $(CXXFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main sp
	$(LAUNCHER) ./main dp
accuracy: accuracy.cpp math_oracle.cpp math_oracle.h cuda_rys_sp.cpp cuda_rys_dp.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) accuracy.cpp math_oracle.cpp -o $@
check: accuracy
	./accuracy
fullcheck: fullcheck.cpp math_oracle.cpp math_oracle.h cuda_rys_sp.cpp cuda_rys_dp.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) fullcheck.cpp math_oracle.cpp -o $@
clean:
	rm -f $(OBJECTS) main accuracy fullcheck
.PHONY: run clean check
