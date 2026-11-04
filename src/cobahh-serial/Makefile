CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11 -Wall -Wextra
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp neuron_update_host.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 1000000 10

clean:
	rm -f $(TARGET) *.o
