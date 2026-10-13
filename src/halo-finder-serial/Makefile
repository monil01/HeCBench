CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CPPFLAGS += -I. -DRCB_UNTHREADED_BUILD -DUSE_SERIAL_COSMO -DID_64 -DPOSVEL_32 -DGRID_32 -DLONG_INTEGER
CXXFLAGS += $(EXTRA_CFLAGS) -std=c++17 -Wall
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
SOURCES = ForceTreeTest.cxx ForceLaw.cxx BHForceTree.cxx RCBForceTree.cxx TreeMath.cxx Partition.cxx Timings.cxx Timer.cxx
OBJECTS = $(SOURCES:.cxx=.o)
HEADERS = $(wildcard *.h)

all: main
main: $(OBJECTS)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@ -lm
%.o: %.cxx $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main 0.5 0.1 10000 0.1 10 N 12 rcb
clean:
	rm -f main $(OBJECTS)
.PHONY: all run clean
