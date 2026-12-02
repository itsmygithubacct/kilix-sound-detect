PROJECT := kilix-sound-detect
COMMAND_NAME := kilix-listen
BUILD_DIR ?= build
PREFIX ?= /usr/local
DESTDIR ?=

CC ?= cc
AR ?= ar
INSTALL ?= install

CPPFLAGS += -D_POSIX_C_SOURCE=200809L -Iinclude
WARNINGS := \
	-Wall -Wextra -Wpedantic -Wconversion -Wshadow \
	-Wstrict-prototypes -Wmissing-prototypes -Wformat=2
CFLAGS ?= -O2 -g
# -MMD -MP: every compile writes down which headers it read, and the
# include at the bottom of this file replays that next time.  Without it,
# editing a header rebuilt nothing and the stale objects still linked.
override CFLAGS += -std=c11 -fPIC $(WARNINGS) -MMD -MP

# Vendored and pinned.  The library depends on nothing but C11, POSIX and
# the ffmpeg binary; only the command needs pixels, which is why the
# terminal stack is below this line and not above it.
SR := third_party/soft-raster
KTS := third_party/kitty-terminal-session
KFB := $(KTS)/third_party/kitty-framebuffer
KIN := $(KTS)/third_party/kitty-input
KKB := $(KIN)/third_party/kitty_keyboard

CMD_CPPFLAGS := -I$(SR)/include -I$(KTS)/include -I$(KFB)/include \
	-I$(KIN)/include -I$(KKB)/include -Isrc
CMD_LDLIBS := -lm -lpthread -lz

CMD_SOURCES := src/main.c src/ksd_app.c src/ksd_ui.c
CMD_VENDOR_SOURCES := \
	$(SR)/src/soft_raster.c \
	$(KTS)/src/kitty_terminal_session.c \
	$(KFB)/src/kitty_framebuffer.c \
	$(KIN)/src/kitty_input.c \
	$(KIN)/src/kitty_input_posix.c \
	$(KKB)/src/kitty_keyboard.c \
	$(KKB)/src/kitty_keyboard_posix.c
CMD_OBJECTS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(CMD_SOURCES))
CMD_VENDOR_OBJECTS := \
	$(patsubst %.c,$(BUILD_DIR)/vendor/%.o,$(notdir $(CMD_VENDOR_SOURCES)))
# Pinned upstream code, built with the conversion warnings off so their
# output cannot bury ours.
VENDOR_CFLAGS := $(CFLAGS) -Wno-conversion -Wno-sign-conversion

LIB_OBJECTS := $(BUILD_DIR)/kilix_sound_detect.o
STATIC_LIB := $(BUILD_DIR)/lib$(PROJECT).a
COMMAND := $(BUILD_DIR)/$(COMMAND_NAME)

TESTS := $(BUILD_DIR)/test-listen $(BUILD_DIR)/test-app $(BUILD_DIR)/test-backpressure

# The classifier and the model fetcher are spawned by name, so a command
# installed without them is a program that can never hear anything.
TOOLS := tools/kilix-listen-classify tools/kilix-sound-fetch-model \
	tools/kilix-sound-runtime tools/kilix-sound-evaluate
TOOL_DATA := tools/kilix_sound_common.py tools/kilix_sound_runtime.py \
	tools/kilix_sound_eval.py tools/yamnet-requirements.txt \
	tools/yamnet-LICENSE.txt tools/yamnet-AUDIOSET.txt

.DEFAULT_GOAL := all
.PHONY: all test sanitize install clean

all: $(COMMAND)

$(BUILD_DIR) $(BUILD_DIR)/vendor:
	mkdir -p $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CMD_CPPFLAGS) $(CFLAGS) -c $< -o $@

$(STATIC_LIB): $(LIB_OBJECTS)
	$(AR) rcs $@ $^

vpath %.c $(sort $(dir $(CMD_VENDOR_SOURCES)))

$(BUILD_DIR)/vendor/%.o: %.c | $(BUILD_DIR)/vendor
	$(CC) $(CPPFLAGS) $(CMD_CPPFLAGS) $(VENDOR_CFLAGS) -c $< -o $@

$(COMMAND): $(CMD_OBJECTS) $(STATIC_LIB) $(CMD_VENDOR_OBJECTS) | $(BUILD_DIR)
	@test -f $(SR)/include/soft_raster.h || { \
		printf 'submodules missing; run: git submodule update --init --recursive\n' >&2; \
		exit 1; }
	$(CC) $(CPPFLAGS) $(CMD_CPPFLAGS) $(CFLAGS) $(LDFLAGS) $^ \
		$(CMD_LDLIBS) -o $@

$(BUILD_DIR)/test-listen: tests/test_listen.c $(STATIC_LIB) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $^ -lm -o $@

$(BUILD_DIR)/test-app: tests/test_app.c $(BUILD_DIR)/ksd_app.o $(STATIC_LIB) \
		| $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CMD_CPPFLAGS) $(CFLAGS) $(LDFLAGS) $^ -lm -o $@

$(BUILD_DIR)/test-backpressure: tests/test_backpressure.c src/kilix_sound_detect.c include/kilix_sound_detect.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $< -lm -o $@

# The command's own --selftest runs here too: it is the only check
# available on a machine that has the program but not this source tree.
$(BUILD_DIR)/test-transport: tests/test_transport.c $(STATIC_LIB) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $^ -lm -o $@

test: $(TESTS) $(COMMAND) $(BUILD_DIR)/test-transport
	@set -e; for binary in $(TESTS); do \
		printf '\n== %s ==\n' "$$binary"; \
		"$$binary"; \
	done; \
	printf '\n== %s --selftest ==\n' "$(COMMAND)"; \
	$(COMMAND) --selftest; \
	python3 -B -m unittest discover -s tests -p 'test_*.py'; \
	printf '\nall test suites passed\n'

sanitize: CFLAGS += -fsanitize=address,undefined -fno-omit-frame-pointer
sanitize: LDFLAGS += -fsanitize=address,undefined
sanitize: clean
	@$(MAKE) --no-print-directory CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)" test

install: all
	$(INSTALL) -d $(DESTDIR)$(PREFIX)/bin
	$(INSTALL) -m 755 $(COMMAND) $(DESTDIR)$(PREFIX)/bin/
	$(INSTALL) -m 755 $(TOOLS) $(DESTDIR)$(PREFIX)/bin/
	$(INSTALL) -m 644 $(TOOL_DATA) $(DESTDIR)$(PREFIX)/bin/
	$(INSTALL) -d $(DESTDIR)$(PREFIX)/include
	$(INSTALL) -m 644 include/kilix_sound_detect.h $(DESTDIR)$(PREFIX)/include/
	$(INSTALL) -d $(DESTDIR)$(PREFIX)/lib
	$(INSTALL) -m 644 $(STATIC_LIB) $(DESTDIR)$(PREFIX)/lib/

clean:
	rm -rf $(BUILD_DIR)

# The header dependencies each compile recorded.  Absent on a clean
# build, hence the dash; the test binaries compile their sources
# directly, so their .d files sit beside the binaries.
-include $(LIB_OBJECTS:.o=.d) $(CMD_OBJECTS:.o=.d) $(CMD_VENDOR_OBJECTS:.o=.d)
-include $(BUILD_DIR)/test-listen.d $(BUILD_DIR)/test-app.d
