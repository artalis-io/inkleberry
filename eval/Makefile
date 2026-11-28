# Optional evaluation build: installed public SDK only; never part of make all/check.
CC ?= cc
PREFIX ?= /usr/local
BUILD ?= build
CFLAGS ?= -O2
SDK_HEADERS = $(addprefix $(PREFIX)/include/,ifn_core.h ifn_version.h ifn_infer.h ifn_infer_inkling.h)
SDK_LIBS = $(wildcard $(PREFIX)/lib/libinkleberry_backend.*)
.PHONY: all check tool-use-check clean FORCE
all: $(BUILD)/client
FORCE:
$(BUILD)/profile.h: settings.py profile.json
	python3 settings.py $@
# Tiny validation consumers intentionally rebuild on explicit make invocation.
# This also handles SDK/flag changes on filesystems with coarse timestamps.
$(BUILD)/client: client.c $(BUILD)/profile.h Makefile FORCE $(SDK_HEADERS) $(SDK_LIBS)
	mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Werror -I$(PREFIX)/include -I$(BUILD) client.c -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -linkleberry_backend $(LDFLAGS) -o $@
check:
	python3 -m unittest discover -s tests -v
tool-use-check:
	$(MAKE) -C tool_use check
clean:
	rm -rf $(BUILD)
