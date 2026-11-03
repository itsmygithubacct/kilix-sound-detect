#include "ksd_ui.h"

#include "kitty_terminal_session.h"
#include "soft_raster.h"

#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define BACKDROP 0x00101014u
#define PANEL 0x00181820u
#define TEXT 0x00C8C8D4u
#define DIM 0x00707884u
#define TRACK 0x00242430u
#define LINE 0x00FF6060u
#define WAVE 0x0050B0FFu

#define ROW_HEIGHT 26
#define LOG_MAX 8

typedef struct log_entry {
    time_t when;
    int class_id;
    float score;
} log_entry;

/* Class colours: speech and shout are people, dog is an animal, the rest
 * are events.  Grouping them by kind makes the wall of bars readable at a
 * glance, which a rainbow does not. */
static uint32_t class_colour(int class_id)
{
    switch (class_id) {
    case KSD_SPEECH:
    case KSD_SHOUT:
        return 0x0060FF80u;
    case KSD_DOG:
        return 0x00FFD060u;
    case KSD_GLASS:
    case KSD_GUNSHOT:
        return 0x00FF6060u;
    case KSD_ALARM:
    case KSD_SIREN:
        return 0x00FF9040u;
    default:
        return 0x0080B0FFu;
    }
}

static void draw_header(sr_canvas *frame, const char *title, float threshold,
                        uint64_t windows, time_t started)
{
    char line[256];
    const long elapsed = (long)(time(NULL) - started);

    sr_fill_rect(frame, 0.0f, 0.0f, (float)frame->w, 26.0f, PANEL, 1.0f);
    (void)snprintf(line, sizeof(line), "listening to %s", title);
    {
        /* Clipped rather than overlapped: a long path is worth showing as
         * much of as fits, and none of it is worth drawing on top of the
         * counters. */
        const int room = (frame->w * 3) / 5;
        int fits = (int)strlen(line);

        while (fits > 3 &&
               sr_text_width_in(SR_FONT_FIXED_8X16, line, 1) > room) {
            line[--fits] = '\0';
        }
        sr_text(frame, 8.0f, 7.0f, line, TEXT, 1.0f, 1);
    }
    (void)snprintf(line, sizeof(line),
                   "fallback %.2f   %llu window%s   %ld:%02ld",
                   (double)threshold, (unsigned long long)windows,
                   windows == 1u ? "" : "s", elapsed / 60, elapsed % 60);
    /* Measured, not guessed at six pixels a character: the right-hand end
     * of a header that runs off the screen is the end that matters. */
    sr_text(frame,
            (float)(frame->w - 8 - sr_text_width_in(SR_FONT_FIXED_8X16, line,
                                                    1)),
            7.0f, line, DIM, 1.0f, 1);
}

/*
 * The last window, drawn as one vertical stroke per column.
 *
 * A waveform rather than a single level number because the shape is what
 * distinguishes a bark from a door: both peak, one twice.
 */
static void draw_wave(sr_canvas *frame, const int16_t *samples, int y,
                      int height)
{
    const int left = 8;
    const int width = frame->w - 16;
    const int middle = y + height / 2;

    sr_fill_rect(frame, (float)left, (float)y, (float)width, (float)height,
                 PANEL, 1.0f);
    sr_line(frame, (float)left, (float)middle, (float)(left + width),
            (float)middle, 1.0f, TRACK, 1.0f, 0, 0);
    if (samples == NULL || width <= 0) {
        return;
    }
    for (int column = 0; column < width; column++) {
        const size_t from = (size_t)column * KSD_WINDOW / (size_t)width;
        size_t to = (size_t)(column + 1) * KSD_WINDOW / (size_t)width;
        int32_t low = 0;
        int32_t high = 0;

        if (to <= from) {
            to = from + 1u;
        }
        for (size_t i = from; i < to && i < KSD_WINDOW; i++) {
            if (samples[i] < low) { low = samples[i]; }
            if (samples[i] > high) { high = samples[i]; }
        }
        {
            const float scale = (float)(height / 2 - 2) / 32768.0f;
            const int top = middle - (int)((float)high * scale);
            const int bottom = middle - (int)((float)low * scale);

            sr_line(frame, (float)(left + column), (float)top,
                    (float)(left + column), (float)bottom, 1.0f, WAVE, 1.0f,
                    0, 0);
        }
    }
}

static void draw_bars(sr_canvas *frame, const float *scores,
                      const float *peaks, ksd_listener *listener, int y)
{
    const int label_width = 76;
    const int left = 8 + label_width;
    const int width = frame->w - left - 64;

    for (int i = 0; i < (int)KSD_CLASS_COUNT; i++) {
        const int row = y + i * ROW_HEIGHT;
        const float score = scores != NULL ? scores[i] : 0.0f;
        const uint32_t colour = class_colour(i);
        const float threshold = ksd_threshold(listener, i);
        const bool over = score >= threshold;
        char value[16];

        sr_text(frame, 8.0f, (float)(row + 4), ksd_label(i),
                over ? TEXT : DIM, 1.0f, 1);
        sr_fill_rect(frame, (float)left, (float)row, (float)width, 16.0f,
                     TRACK, 1.0f);
        if (score > 0.0f) {
            sr_fill_rect(frame, (float)left, (float)row,
                         (float)width * score, 16.0f, colour,
                         over ? 1.0f : 0.45f);
        }
        {
            const float x = (float)left + (float)width * threshold;
            sr_line(frame, x, (float)row, x, (float)(row + 16), 1.0f,
                    LINE, 0.7f, 4, 4);
        }
        /* Peak-hold: what it nearly said, a moment ago. */
        if (peaks != NULL && peaks[i] > 0.01f) {
            const float x = (float)left + (float)width * peaks[i];

            sr_line(frame, x, (float)row, x, (float)(row + 16), 1.0f,
                    colour, 0.8f, 0, 0);
        }
        (void)snprintf(value, sizeof(value), "%.2f", (double)score);
        sr_text(frame, (float)(left + width + 8), (float)(row + 4), value,
                over ? TEXT : DIM, 1.0f, 1);
    }

}

static void draw_log(sr_canvas *frame, const log_entry *entries, size_t count,
                     int y)
{
    char line[128];

    sr_text(frame, 8.0f, (float)y, "heard", DIM, 1.0f, 1);
    if (count == 0u) {
        sr_text(frame, 8.0f, (float)(y + 16), "nothing yet", DIM, 1.0f, 1);
        return;
    }
    for (size_t i = 0u; i < count && i < LOG_MAX; i++) {
        const log_entry *entry = &entries[count - 1u - i];
        struct tm parts;
        char when[16] = "?";

        if (localtime_r(&entry->when, &parts) != NULL) {
            (void)strftime(when, sizeof(when), "%H:%M:%S", &parts);
        }
        (void)snprintf(line, sizeof(line), "%s  %-8s %.2f", when,
                       ksd_label(entry->class_id), (double)entry->score);
        sr_text(frame, 8.0f, (float)(y + 16 + (int)i * 14), line,
                class_colour(entry->class_id), 1.0f, 1);
    }
}

/*
 * The whole picture, in one place, so the live view and the rendered
 * still cannot drift apart.  A debug view that differs from the real one
 * is a debug view that lies about it.
 */
static void compose(sr_canvas *frame, ksd_listener *listener,
                    const char *title, float threshold, const float *peaks,
                    const log_entry *log, size_t log_count, time_t started)
{
    const int wave_y = 34;
    const int wave_h = frame->h > 420 ? 96 : 56;
    const int bars_y = wave_y + wave_h + 16;

    sr_clear(frame, BACKDROP);
    draw_header(frame, title, threshold, ksd_windows(listener), started);
    draw_wave(frame, ksd_samples(listener), wave_y, wave_h);
    draw_bars(frame, ksd_scores(listener), peaks, listener, bars_y);
    draw_log(frame, log, log_count,
             bars_y + (int)KSD_CLASS_COUNT * ROW_HEIGHT + 12);
    sr_text(frame, 8.0f, (float)(frame->h - 16),
            "q quit    [ ] threshold    r reset peaks", DIM, 1.0f, 1);
}

int ksd_ui_render(
    ksd_listener *listener, const char *title, float threshold, int width,
    int height, int seconds, const char *path)
{
    sr_canvas frame;
    log_entry log[8];
    float peaks[KSD_CLASS_COUNT];
    size_t log_count = 0u;
    const time_t started = time(NULL);
    const time_t deadline = started + (seconds > 0 ? seconds : 20);
    FILE *file;

    if (listener == NULL || path == NULL) {
        return 1;
    }
    (void)memset(peaks, 0, sizeof(peaks));
    /* Wait for something to draw: a picture of an empty meter proves
     * only that the program starts. */
    while (time(NULL) < deadline) {
        ksd_event heard[KSD_CLASS_COUNT];
        size_t count = 0u;
        struct timespec pause = {0, 20 * 1000 * 1000};

        if (ksd_step(listener, heard, KSD_CLASS_COUNT, &count)) {
            const float *scores = ksd_scores(listener);
            bool interesting = false;

            for (size_t i = 0u; i < KSD_CLASS_COUNT && scores != NULL; i++) {
                if (scores[i] > peaks[i]) {
                    peaks[i] = scores[i];
                }
                if (scores[i] >= ksd_threshold(listener, (int)i)) {
                    interesting = true;
                    if (log_count < 8u) {
                        log[log_count].when = time(NULL);
                        log[log_count].class_id = (int)i;
                        log[log_count].score = scores[i];
                        log_count++;
                    }
                }
            }
            /* Keep going until something crosses the line.  A picture of
             * the first second of a recording is a picture of somebody
             * clearing their throat, and proves only that the program
             * starts. */
            if (interesting) {
                break;
            }
            continue;
        }
        if (ksd_error(listener) != NULL) {
            break;
        }
        (void)nanosleep(&pause, NULL);
    }
    if (ksd_windows(listener) == 0u ||
        (ksd_error(listener) != NULL && strcmp(ksd_error(listener), "the audio ended") != 0))
        return 1;
    if (!sr_canvas_init(&frame, width, height)) {
        return 1;
    }
    compose(&frame, listener, title, threshold, peaks, log, log_count,
            started);
    file = fopen(path, "wb");
    if (file == NULL) {
        sr_canvas_free(&frame);
        return 1;
    }
    (void)fprintf(file, "P6\n%d %d\n255\n", width, height);
    for (int i = 0; i < width * height; i++) {
        const uint32_t pixel = frame.px[i];

        (void)fputc((int)((pixel >> 16) & 0xFFu), file);
        (void)fputc((int)((pixel >> 8) & 0xFFu), file);
        (void)fputc((int)(pixel & 0xFFu), file);
    }
    sr_canvas_free(&frame);
    return fclose(file) == 0 ? 0 : 1;
}

int ksd_ui_run(ksd_listener *listener, const char *title, float threshold)
{
    kittyts_session session;
    kittyts_options options;
    sr_canvas frame;
    uint8_t *rgba = NULL;
    log_entry log[64];
    size_t log_count = 0u;
    float peaks[KSD_CLASS_COUNT];
    const time_t started = time(NULL);
    time_t last_draw = 0;
    bool running = true;
    int width;
    int height;

    if (listener == NULL) {
        return 1;
    }
    (void)memset(peaks, 0, sizeof(peaks));
    kittyts_session_init(&session);
    kittyts_options_init(&options);
    if (kittyts_start(&session, STDIN_FILENO, STDOUT_FILENO, &options) != 0) {
        (void)fprintf(stderr, "kilix-listen: %s\n",
                      errno == ENOTSUP
                          ? "this terminal does not support graphics"
                          : strerror(errno));
        return 1;
    }
    width = kittyts_width(&session);
    height = kittyts_height(&session);
    if (!sr_canvas_init(&frame, width, height)) {
        kittyts_stop(&session);
        return 1;
    }
    rgba = malloc((size_t)width * (size_t)height * 4u);
    if (rgba == NULL) {
        sr_canvas_free(&frame);
        kittyts_stop(&session);
        return 1;
    }

    while (running) {
        struct pollfd descriptor = {STDIN_FILENO, POLLIN, 0};
        kittykb_event key;
        ksd_event heard[KSD_CLASS_COUNT];
        size_t count = 0u;   /* unused: the view thresholds for itself */
        bool dirty = false;

        if (ksd_step(listener, heard, KSD_CLASS_COUNT, &count)) {
            const float *scores = ksd_scores(listener);

            /* Views and event callers share the listener policy. */
            for (size_t i = 0u; i < KSD_CLASS_COUNT && scores != NULL; i++) {
                if (scores[i] > peaks[i]) {
                    peaks[i] = scores[i];
                }
                if (scores[i] < ksd_threshold(listener, (int)i)) {
                    continue;
                }
                if (log_count == sizeof(log) / sizeof(log[0])) {
                    (void)memmove(&log[0], &log[1],
                                  sizeof(log) - sizeof(log[0]));
                    log_count--;
                }
                log[log_count].when = time(NULL);
                log[log_count].class_id = (int)i;
                log[log_count].score = scores[i];
                log_count++;
            }
            dirty = true;
        } else if (ksd_error(listener) != NULL) {
            running = false;
        }
        /* Redrawn on a new window, and once a second regardless so the
         * clock moves while a quiet room says nothing. */
        if (dirty || time(NULL) != last_draw) {
            last_draw = time(NULL);
            compose(&frame, listener, title, threshold, peaks, log,
                    log_count, started);
            if (sr_pack_rgba(&frame, rgba,
                             (size_t)width * (size_t)height * 4u)) {
                (void)kittyts_present(&session, rgba, width, height);
            }
        }
        if (poll(&descriptor, 1u, 40) > 0) {
            (void)kittyts_read_input(&session);
        }
        while (kittyts_next_key_event(&session, &key)) {
            if (key.action == KITTYKB_ACTION_RELEASE) {
                continue;
            }
            if (key.key == 'q' || key.key == KITTYKB_KEY_ESCAPE) {
                running = false;
                break;
            }
            if (key.key == '[' || key.key == ']') {
                float values[KSD_CLASS_COUNT];
                float delta = key.key == '[' ? -0.05f : 0.05f;
                for (int i = 0; i < (int)KSD_CLASS_COUNT; i++) {
                    values[i] = ksd_threshold(listener, i) + delta;
                    if (values[i] < 0.0f) values[i] = 0.0f;
                    if (values[i] > 1.0f) values[i] = 1.0f;
                }
                (void)ksd_set_thresholds(listener, values);
            }
            if (key.key == '[') {
                threshold -= 0.05f;
            } else if (key.key == ']') {
                threshold += 0.05f;
            } else if (key.key == 'r') {
                (void)memset(peaks, 0, sizeof(peaks));
            }
            if (threshold < 0.0f) { threshold = 0.0f; }
            if (threshold > 1.0f) { threshold = 1.0f; }
            last_draw = 0;
        }
    }

    free(rgba);
    sr_canvas_free(&frame);
    kittyts_stop(&session);
    if (ksd_error(listener) != NULL) {
        (void)fprintf(stderr, "kilix-listen: %s\n", ksd_error(listener));
        if (strcmp(ksd_error(listener), "the audio ended") != 0) return 1;
    }
    return ksd_windows(listener) > 0u ? 0 : 1;
}
