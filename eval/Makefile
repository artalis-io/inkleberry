# Optional evaluation build: installed public SDK only; never part of make all/check.
CC ?= cc
PREFIX ?= /usr/local
BUILD ?= build
CFLAGS ?= -O2
.PHONY: all check tool-use-check clean
all: $(BUILD)/client
$(BUILD)/profile.h: settings.py profile.json
	python3 settings.py $@
$(BUILD)/client: client.c $(BUILD)/profile.h
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Werror -I$(PREFIX)/include -I$(BUILD) client.c -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -linkleberry_backend -o $@
check:
	python3 -m unittest discover -s tests -v
tool-use-check:
	$(MAKE) -C tool_use check
clean:
	rm -rf $(BUILD)
