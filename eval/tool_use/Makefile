# Optional evaluation consumer; installed SDK only, independent of other suites.
CC ?= cc
PREFIX ?= /usr/local
BUILD ?= build
CFLAGS ?= -O2
SDK_HEADERS = $(addprefix $(PREFIX)/include/,ifn_core.h ifn_version.h ifn_infer.h ifn_infer_inkling.h)
SDK_LIBS = $(PREFIX)/lib/libinkleberry.a $(wildcard $(PREFIX)/lib/libinkleberry_backend.*)
.PHONY: all check clean FORCE
all: $(BUILD)/worker
FORCE:
# Tiny validation consumers intentionally rebuild on explicit make invocation.
# This also handles SDK/flag changes on filesystems with coarse timestamps.
$(BUILD)/worker: worker.c Makefile FORCE $(SDK_HEADERS) $(SDK_LIBS)
	mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Werror -I$(PREFIX)/include $< $(PREFIX)/lib/libinkleberry.a -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -linkleberry_backend $(LDFLAGS) -lm -o $@
check:
	python3 -m unittest discover -s tests -v
clean:
	rm -rf $(BUILD)
