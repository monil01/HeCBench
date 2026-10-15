CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)
DUMP ?= no
ifeq ($(DUMP),yes)
CPPFLAGS += -DDUMP
endif

$(TARGET): main.cpp kernels.cpp capture.cpp kernels.h tables.h capture.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fno-lto main.cpp kernels.cpp capture.cpp -o $@ $(LDFLAGS)

accuracy: accuracy.cpp reference.cpp kernels.cpp kernels.h reference.h tables.h
	$(CXX) $(CXXFLAGS) -fno-lto accuracy.cpp reference.cpp kernels.cpp -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) accuracy *.o

.PHONY: all run clean
