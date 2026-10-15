CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
LDFLAGS ?= -lm
TARGET = main
OBJECTS = main.o reference.o kernels.o offload.o state_io.o

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $@ $(LDFLAGS)

main.o: main.cpp utils.h hypterm.h state_io.h
	$(CXX) $(CXXFLAGS) -c main.cpp -o $@

reference.o: reference.cpp utils.h
	$(CXX) $(CXXFLAGS) -c reference.cpp -o $@

kernels.o: kernels.cpp hypterm.h
	$(CXX) $(CXXFLAGS) -c kernels.cpp -o $@

offload.o: offload.cpp hypterm.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

state_io.o: state_io.cpp state_io.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET) 100

clean:
	rm -f $(TARGET) $(OBJECTS)

.PHONY: all run clean
