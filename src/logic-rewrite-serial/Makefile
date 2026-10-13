CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = aig_manager.cpp balance.cpp print.cpp refactor_core.cpp refactor.cpp refactor_mffc.cpp rewrite.cpp strash.cpp truth.cpp command_manager.cpp main.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
ifeq ($(DEBUG),yes)
CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
LDFLAGS = $(EXTRA_LDFLAGS)
SANFLAGS = -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp *.h *.cuh
	$(CC) $(CFLAGS) -c $< -o $@
main-sanitize: $(source:.cpp=.san.o)
	$(CC) $(SANFLAGS) $^ -o $@
%.san.o: %.cpp *.h *.cuh
	$(CC) $(SANFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj) $(source:.cpp=.san.o) main-sanitize hyp_resyn2.aig
run: $(program)
	$(LAUNCHER) ./$(program) -c "read ./benchmarks/arithmetic/hyp.aig; resyn2; write hyp_resyn2.aig"
.PHONY: clean run
