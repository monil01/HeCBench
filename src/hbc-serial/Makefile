CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g -DDEBUG
endif
$(program): main.cpp Makefile
	$(CC) $(CFLAGS) main.cpp -o $@ $(LDFLAGS)
clean:
	rm -f main main.o output.txt
graphs/breast_coexpress.txt:
	curl -fL --retry 2 https://hecbench-geekdude.s3.amazonaws.com/files/md5/15/0f618aa33568b1b8c1c857b6e8a3ac -o test_graph.tar.gz
	printf '%s\n' '150f618aa33568b1b8c1c857b6e8a3ac  test_graph.tar.gz' | md5sum -c -
	tar -xzf test_graph.tar.gz graphs/breast_coexpress.txt
run: $(program) graphs/breast_coexpress.txt
	$(LAUNCHER) ./$(program) -i ./graphs/breast_coexpress.txt -v --printscores=output.txt
