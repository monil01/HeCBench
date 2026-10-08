CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
LDFLAGS ?= -lm
TARGET = main
OBJECTS = main.o reference.o kernels.o

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $@ $(LDFLAGS)

main.o: main.cpp utils.h
	$(CXX) $(CXXFLAGS) -c main.cpp -o $@

reference.o: reference.cpp utils.h
	$(CXX) $(CXXFLAGS) -c reference.cpp -o $@

kernels.o: kernels.cpp
	$(CXX) $(CXXFLAGS) -c kernels.cpp -o $@

run: $(TARGET)
	./$(TARGET) 1

clean:
	rm -f $(TARGET) $(OBJECTS)

.PHONY: all run clean
