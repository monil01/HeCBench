CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
CXXFLAGS += -fno-lto
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.o kernel.o reference.o common.o capture.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

%.o: %.cpp common.h kernel.h reference.h capture.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

accuracy: accuracy.o kernel.o reference.o common.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 8 1024 768 2000
	./$(TARGET) 8 1024 12288 2000

clean:
	rm -f $(TARGET) accuracy main.o kernel.o reference.o common.o capture.o accuracy.o

.PHONY: all run clean
