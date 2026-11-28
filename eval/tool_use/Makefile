# Optional evaluation consumer; installed SDK only, independent of other suites.
CC ?= cc
PREFIX ?= /usr/local
BUILD ?= build
CFLAGS ?= -O2
.PHONY: all check clean
all: $(BUILD)/worker
$(BUILD)/worker: worker.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Werror -I$(PREFIX)/include $< $(PREFIX)/lib/libinkleberry.a -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -linkleberry_backend -lm -o $@
check:
	python3 -m unittest discover -s tests -v
clean:
	rm -rf $(BUILD)
