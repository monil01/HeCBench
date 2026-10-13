CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-fast-math
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
program = main
.PHONY: all run smoke check clean
all: $(program)
$(program): main.cpp alignment.h blosum.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@
accuracy: accuracy.cpp alignment.h blosum.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
run: $(program)
	$(LAUNCHER) ./$(program) ./test-data/protein-reference.fasta ./test-data/protein-query.fasta test_regression_protein_out
	diff test_regression_protein_out ./test-data/result_aa
smoke: $(program)
	$(LAUNCHER) ./$(program) fixtures/smoke-reference.fasta fixtures/smoke-query.fasta smoke-result.tsv
	diff smoke-result.tsv fixtures/smoke-expected.tsv
check: accuracy
	python3 audit_source.py
	./accuracy
clean:
	rm -f main main.o accuracy accuracy-sanitize
