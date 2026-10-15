CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -fno-lto
TARGET := main
SOURCES := main.cpp kernels.cpp operations.cpp verify.cpp observer.cpp state_io.cpp
OBJECTS := $(SOURCES:.cpp=.o)

.PHONY: all run clean
all: $(TARGET)
$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $@
%.o: %.cpp kernels.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
run: $(TARGET)
	./$(TARGET) 1000
clean:
	rm -f $(TARGET) *.o
