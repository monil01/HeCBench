CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11 -Wall -Wextra
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

lp1.mtx: ../sptrsv-sycl/lp1.mtx.tgz
	printf '%s\n' '0b9d0a6f4b647c7b8416b1e268a86c3b5c29ff0ae51824aac1f7acba050d94f2  ../sptrsv-sycl/lp1.mtx.tgz' | sha256sum -c -
	tar -xzf ../sptrsv-sycl/lp1.mtx.tgz lp1.mtx

run: $(TARGET) lp1.mtx
	./$(TARGET) lp1.mtx 2000

clean:
	rm -f $(TARGET) *.o
