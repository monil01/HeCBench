CXX = g++
LAUNCHER ?=
CPPFLAGS += -I../snicit-cuda/3rd-party '-DSNICIT_SOURCE_DIR="$(CURDIR)"'
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
CXXFLAGS += -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize $(EXTRA_CFLAGS)
objects = main.o snicit.o
.PHONY: all run clean check data
all: main snicit
main: $(objects)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@
snicit: main
	cp main $@
accuracy: accuracy.o snicit.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@
check: accuracy
	./accuracy
%.o: %.cpp snicit.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
run: main
	$(LAUNCHER) bash ./run.sh $(ARGS)
data:
	bash ./fetch_data.sh
clean:
	$(RM) main snicit accuracy main.o snicit.o accuracy.o main.d snicit.d accuracy.d
-include main.d snicit.d accuracy.d
