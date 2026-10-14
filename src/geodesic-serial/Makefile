CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=

program = main
source = main.cpp
obj = main.o

CXXFLAGS += $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
endif

# Prefer original shared input, otherwise an exact copy in this serial port.
LOCATIONS ?= $(if $(wildcard ../geodesic-sycl/locations.txt),../geodesic-sycl/locations.txt,locations.txt)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

.PHONY: clean run
clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) $(LOCATIONS) 1000
