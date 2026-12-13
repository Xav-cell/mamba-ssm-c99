CC         := gcc
CFLAGS     := -O3 -std=c99 -Wall -Wextra -Werror -Iinclude
LDFLAGS    := -lm
ASAN_FLAGS := -O1 -g -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude

CORE_SRCS := src/mamba.c

.PHONY: all test asan bench plot clean

all: test asan bench plot

bin_test: $(CORE_SRCS) tests/test_suite.c include/mamba.h
	$(CC) $(CFLAGS) $(CORE_SRCS) tests/test_suite.c -o bin_test $(LDFLAGS)

bin_test_asan: $(CORE_SRCS) tests/test_suite.c include/mamba.h
	$(CC) $(ASAN_FLAGS) $(CORE_SRCS) tests/test_suite.c -o bin_test_asan $(LDFLAGS)

bin_bench: $(CORE_SRCS) src/bench_main.c include/mamba.h
	$(CC) $(CFLAGS) $(CORE_SRCS) src/bench_main.c -o bin_bench $(LDFLAGS)

test: bin_test
	./bin_test

asan: bin_test_asan
	ASAN_OPTIONS=detect_leaks=1 ./bin_test_asan

bench: bin_bench
	mkdir -p results
	./bin_bench

plot: bench
	python3 tools/plot_scaling.py

clean:
	rm -f bin_test bin_test_asan bin_bench results/*.csv results/*.png
